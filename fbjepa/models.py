"""models.py - every neural network in the project.

JEPA world model (LeWorldModel-style, Maes et al. 2026):
    Encoder        fire state (burning, burned: 2 x 64 x 64) -> latent vector z (192 numbers)
    ActionEncoder  fuel breaks + landscape (5 x 64 x 64)     -> action vector a (192 numbers)
    Predictor      z_0..z_t and a                            -> z_1..z_t+1 (next latents)
    SIGReg         keeps the latents spread out like a standard Gaussian,
                   so the encoder can't "cheat" by mapping everything to one point
Readout head:      z -> fraction of the map burned
Pixel world model: the baseline that predicts the next picture itself, not a latent

Several pieces are adapted from the official le-wm code (module.py, jepa.py):
SIGReg, the AdaLN-zero conditioned transformer block, and the MLP projectors.
"""
import torch
import torch.nn.functional as F
from torch import nn

from common import GRID, OBS_CHANNELS

FIRE_CH = 2                  # encoder input: burning, burned
COND_CH = 1 + OBS_CHANNELS - FIRE_CH  # action input: breaks + elevation, wind x, wind y, moisture


# --------------------------------------------------------------------------
# Transformer building blocks
# --------------------------------------------------------------------------
class Attention(nn.Module):
    """Multi-head self-attention: every token looks at the other tokens."""

    def __init__(self, dim, heads, dim_head, dropout=0.0):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)    # queries, keys, values in one go
        self.to_out = nn.Linear(inner, dim)

    def forward(self, x, causal):
        B, T, _ = x.shape                                       # batch, tokens, features
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # split features into heads: (B, T, heads*d) -> (B, heads, T, d)
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        drop = self.dropout if self.training else 0.0
        # causal=True: token t may only look at tokens 0..t (no peeking at the future)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = out.transpose(1, 2).reshape(B, T, -1)            # join the heads back together
        return self.to_out(out)


class FeedForward(nn.Module):
    """Two-layer MLP applied to each token on its own."""

    def __init__(self, dim, hidden, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Plain transformer block (used inside the encoder)."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x), causal=False)          # "+ x" = residual connection
        x = x + self.mlp(self.norm2(x))
        return x


class ConditionalBlock(nn.Module):
    """Transformer block whose behaviour is steered by a condition vector c (the action).

    AdaLN-zero (as in le-wm and DiT): from c we compute a shift, a scale and a
    gate for each half of the block. The last layer starts at zero, so at the
    start of training the block ignores c and learns to use it gradually.
    """

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(dim, mlp_dim, dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)                     # the "zero" in AdaLN-zero
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1               # action changes the normalised input
        x = x + gate1 * self.attn(h, causal=True)               # and how much of the output is kept
        h = self.norm2(x) * (1 + scale2) + shift2
        x = x + gate2 * self.mlp(h)
        return x


class MLP(nn.Module):
    """Projector used after the encoder and after the predictor (as in le-wm).

    BatchNorm in the middle normalises each feature over the batch.
    """

    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden),
                                 nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        shape = x.shape
        return self.net(x.reshape(-1, shape[-1])).reshape(shape)  # BatchNorm1d wants (N, D)


# --------------------------------------------------------------------------
# JEPA parts
# --------------------------------------------------------------------------
class Encoder(nn.Module):
    """Small Vision Transformer (ViT): fire state -> one latent vector.

    The 64x64 map is cut into 8x8 patches (64 patches). Each patch becomes a
    token; an extra learned [CLS] token collects a summary of the whole map,
    and its final value is the latent z. le-wm uses ViT-Tiny (width 192,
    12 layers) on 224x224 images; our maps are smaller and simpler, so we use 6 layers.
    """

    def __init__(self, dim=192, depth=6, heads=3, patch=8, mlp_dim=768):
        super().__init__()
        n_patches = (GRID // patch) ** 2
        # a convolution with stride = kernel = patch size cuts and embeds patches in one step
        self.patchify = nn.Conv2d(FIRE_CH, dim, kernel_size=patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)  # where each patch is
        self.blocks = nn.ModuleList([Block(dim, heads, dim // heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):                                       # x: (N, 2, 64, 64)
        x = self.patchify(x).flatten(2).transpose(1, 2)         # (N, 64 patches, dim)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos               # (N, 65, dim)
        for block in self.blocks:
            x = block(x)
        return self.norm(x[:, 0])                               # the CLS token = summary


class ActionEncoder(nn.Module):
    """Small CNN: fuel-break mask + the landscape it sits on -> action vector.

    Input channels: fuel breaks (1 = break), elevation, wind x, wind y, moisture.
    le-wm's actions are a few numbers (e.g. a push direction), so it uses an MLP.
    Our action is a whole map, so we use convolutions that halve the size
    four times: 64 -> 32 -> 16 -> 8 -> 4, then flatten and squeeze to dim numbers.

    Why the landscape is here and not in the encoder: in our first test the
    encoder put almost all of its 192 numbers into wind and terrain (which
    differ a lot between landscapes) and almost nothing into the fire shape
    (which is what fuel breaks change). Fire state in the encoder, everything
    the fire moves through in the action, fixed that (see the explainer).
    """

    def __init__(self, dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(COND_CH, 32, 3, stride=2, padding=1), nn.GELU(),  # 32 x 32
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),    # 16 x 16
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),   # 8 x 8
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),  # 4 x 4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, dim * 4), nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, mask, land):                              # mask (B, 64, 64), land (B, 4, 64, 64)
        return self.net(torch.cat([mask[:, None].float(), land], dim=1))


class Predictor(nn.Module):
    """Causal transformer over time: latents z_0..z_t + action -> predicted z_1..z_t+1.

    Same design as le-wm's ARPredictor: one token per time step, a learned
    time-position embedding, and AdaLN-zero blocks conditioned on the action.
    Our fuel breaks are built before the fire, so the action is the same at
    every time step.
    """

    def __init__(self, dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048,
                 max_frames=7, dropout=0.1):
        super().__init__()
        self.time_pos = nn.Parameter(torch.randn(1, max_frames, dim) * 0.02)
        self.blocks = nn.ModuleList([ConditionalBlock(dim, heads, dim_head, mlp_dim, dropout)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, z, a):                                    # z: (B, T, dim), a: (B, dim)
        T = z.shape[1]
        x = z + self.time_pos[:, :T]                            # tell it which minute each token is
        c = a[:, None].expand(-1, T, -1)                        # same action for every step
        for block in self.blocks:
            x = block(x, c)
        return self.norm(x)


class CrossAttention(nn.Module):
    """Each time token (a query) looks at all 64 map patches of the action (keys/values)."""

    def __init__(self, dim, heads, dim_head, dropout=0.0):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dropout = dropout
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim)

    def forward(self, x, ctx):                                 # x (B, T, dim), ctx (B, 64, dim)
        B, T, _ = x.shape
        q = self.to_q(x).view(B, T, self.heads, -1).transpose(1, 2)
        k, v = self.to_kv(ctx).chunk(2, dim=-1)
        k, v = (t.view(B, ctx.shape[1], self.heads, -1).transpose(1, 2) for t in (k, v))
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)  # no causal mask: the map is fixed
        return self.to_out(out.transpose(1, 2).reshape(B, T, -1))


class CrossBlock(nn.Module):
    """Predictor block for the spatial action: look back in time, then look at the map, then think."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.cross = CrossAttention(dim, heads, dim_head, dropout)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x, ctx):
        x = x + self.attn(self.norm1(x), causal=True)          # earlier minutes of this fire
        x = x + self.cross(self.norm2(x), ctx)                 # where the breaks, hills and wind are
        x = x + self.mlp(self.norm3(x))
        return x


class SpatialActionEncoder(nn.Module):
    """Fuel breaks + landscape -> 64 tokens, one per 8x8 patch of the map (not one vector).

    The vector ActionEncoder squeezes the whole layout into 192 numbers, so the
    predictor must guess WHERE the breaks are from a summary. The pixel model,
    which planned better, sees every cell. Here the predictor can attend to the
    exact patches near the fire, the way the encoder's ViT sees the fire.
    """

    def __init__(self, dim=192, patch=8, depth=2, heads=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(COND_CH, 32, 3, padding=1), nn.GELU())  # sharpen thin lines
        self.patchify = nn.Conv2d(32, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, (GRID // patch) ** 2, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, dim // heads, dim * 4) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, mask, land):                              # -> (B, 64, dim)
        x = self.stem(torch.cat([mask[:, None].float(), land], dim=1))
        x = self.patchify(x).flatten(2).transpose(1, 2) + self.pos
        for block in self.blocks:
            x = block(x)                                       # patches share information
        return self.norm(x)


class SpatialPredictor(nn.Module):
    """Like Predictor, but conditioned on the 64 action tokens through cross-attention."""

    def __init__(self, dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048,
                 max_frames=7, dropout=0.1):
        super().__init__()
        self.time_pos = nn.Parameter(torch.randn(1, max_frames, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossBlock(dim, heads, dim_head, mlp_dim, dropout)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, z, a):                                   # z (B, T, dim), a (B, 64, dim)
        x = z + self.time_pos[:, :z.shape[1]]
        for block in self.blocks:
            x = block(x, a)
        return self.norm(x)


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (copied from le-wm module.py).

    Goal: the batch of latents should look like samples from a standard normal
    distribution in every direction. Checking all 192 dimensions at once is hard,
    so we take num_proj random directions, project the latents onto each
    (a 1-D cloud of numbers), and measure how far each 1-D cloud is from a
    standard normal bell curve with the Epps-Pulley test, which compares
    characteristic functions at a few points t. Averaging gives one number.
    If the encoder collapsed (all latents equal), this number would be large.
    """

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)                         # points where we compare
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt)                  # trapezoid rule for the integral
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)                   # char. function of N(0,1)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, z):                                       # z: (T, B, dim)
        A = torch.randn(z.shape[-1], self.num_proj, device=z.device)
        A = A / A.norm(dim=0)                                   # random unit directions
        x_t = (z @ A).unsqueeze(-1) * self.t                    # projections times each t
        # empirical char. function = mean of cos + i*sin over the batch; compare to phi
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * z.shape[-2]          # integrate, scale by batch size
        return statistic.mean()


class JEPA(nn.Module):
    """Encoder + action encoder + predictor + projectors, trained end to end."""

    def __init__(self, dim=192, enc_depth=6, pred_depth=6, action="vector"):
        super().__init__()
        self.encoder = Encoder(dim=dim, depth=enc_depth)
        self.projector = MLP(dim, 2048)                         # le-wm: projector after encoder
        if action == "spatial":                                 # breaks as a map of 64 tokens
            self.action_encoder = SpatialActionEncoder(dim)
            self.predictor = SpatialPredictor(dim=dim, depth=pred_depth)
        else:                                                   # breaks as one vector (le-wm style)
            self.action_encoder = ActionEncoder(dim)
            self.predictor = Predictor(dim=dim, depth=pred_depth)
        self.pred_proj = MLP(dim, 2048)                         # le-wm: projector after predictor

    def encode(self, obs):
        """obs (B, T, 6, 64, 64) -> latents (B, T, dim). Only the 2 fire channels are used."""
        B, T = obs.shape[:2]
        z = self.encoder(obs[:, :, :FIRE_CH].flatten(0, 1))     # encode all frames as one big batch
        return self.projector(z).view(B, T, -1)

    def act(self, masks, obs):
        """Action from the fuel breaks and the landscape channels of minute 0.

        (B, dim) for the vector version, (B, 64, dim) for the spatial version.
        """
        return self.action_encoder(masks, obs[:, 0, FIRE_CH:])

    def predict(self, z, a):
        """latents (B, T, dim) + action (B, dim) -> next latents (B, T, dim)."""
        return self.pred_proj(self.predictor(z, a))

    @torch.no_grad()
    def rollout(self, z0, a, steps=6):
        """Imagine the fire forward from minute 0 with a fuel-break layout.

        z0: (B, 1, dim) start latent, a: (B, dim) action vector from act()
        returns (B, steps+1, dim): z_0 and the predicted z_5min .. z_30min
        Each new prediction is fed back in as input (autoregressive).
        """
        z = z0
        for _ in range(steps):
            nxt = self.predict(z, a)[:, -1:]                    # only the newest step is new
            z = torch.cat([z, nxt], dim=1)
        return z

    def loss(self, obs, masks, sigreg, lam, roll_weight=1.0, pair_weight=0.0):
        """Training loss: next-latent prediction error + rollout error + lam * SIGReg.

        le-wm uses only the first part ("teacher forcing": the predictor always
        gets the REAL previous latents). Our planner instead starts from minute 0
        and must imagine all 6 steps on its own. With teacher forcing alone, our
        first PC run predicted one step well, but its 6-step rollouts drifted
        far off (error as big as the latents themselves), so the readout could
        not read them. The rollout term trains exactly what the planner does:
        start from z_0, feed each prediction back in, and compare every
        imagined step with the real latent.

        pair_weight > 0 adds the "counterfactual pair" term. Then the batch's
        second half holds, for each fire in the first half, another layout on
        the SAME landscape. The planner only cares how layouts DIFFER, and those
        differences are small next to the differences between landscapes, so
        the plain losses barely notice them. This term compares the imagined
        difference between the two layouts with the real difference, divided by
        the size of the real difference, so small differences count fully.
        Returns also the last imagined latent (for the optional burned-area head).
        """
        z = self.encode(obs)                                    # (B, 7, dim)
        a = self.act(masks, obs)
        pred = self.predict(z[:, :-1], a)                       # predict z_1..z_6 from z_0..z_5
        pred_loss = (pred - z[:, 1:]).pow(2).mean()             # no stop-gradient, as in le-wm
        roll = z[:, :1]                                         # start: real minute 0 only
        for _ in range(z.shape[1] - 1):                         # 6 imagined steps, WITH gradients
            roll = torch.cat([roll, self.predict(roll, a)[:, -1:]], dim=1)
        roll_loss = (roll[:, 1:] - z[:, 1:]).pow(2).mean()
        sig_loss = sigreg(z.transpose(0, 1))                    # SIGReg wants (T, B, dim)
        total = pred_loss + roll_weight * roll_loss + lam * sig_loss
        pair_loss = torch.zeros((), device=z.device)
        if pair_weight > 0:
            h = z.shape[0] // 2                                 # first half vs. its sibling layouts
            # .detach(): the real difference is only a target. Without it (our first
            # try) the easiest way to shrink this loss was to make ALL latents the
            # same, and the encoder collapsed (SIGReg rose to 25, readout R2 = 0).
            real_diff = (z[:h, 1:] - z[h:, 1:]).detach()        # how the real futures differ
            imag_diff = roll[:h, 1:] - roll[h:, 1:]             # how the imagined futures differ
            scale = real_diff.pow(2).mean().detach() + 1e-6     # typical size of a real difference
            pair_loss = (imag_diff - real_diff).pow(2).mean() / scale
            total = total + pair_weight * pair_loss
        return total, pred_loss, roll_loss, sig_loss, pair_loss, roll[:, -1]


# --------------------------------------------------------------------------
# Readout head
# --------------------------------------------------------------------------
class Readout(nn.Module):
    """Latent z -> fraction of the 64x64 map that is burning or burned.

    Trained after the JEPA, with the JEPA frozen. The sigmoid keeps the output
    between 0 and 1, like a real fraction.
    """

    def __init__(self, dim=192, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(z)).squeeze(-1)


# --------------------------------------------------------------------------
# Baseline: pixel-space world model
# --------------------------------------------------------------------------
class PixelWorldModel(nn.Module):
    """Predicts the next fire picture directly (every cell), not a latent.

    A small U-Net: the input is the 6 picture channels plus the fuel-break mask;
    the output is, for each cell, the chance it is burning and the chance it is
    burned 5 minutes later. "Skip" connections pass fine detail from the
    downward path straight to the upward path.
    """

    def __init__(self, width=32):
        super().__init__()
        w = width

        def conv(cin, cout):                                    # two 3x3 conv layers
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.GELU())

        self.down1 = conv(OBS_CHANNELS + 1, w)                  # 64 x 64
        self.down2 = conv(w, 2 * w)                             # 32 x 32
        self.down3 = conv(2 * w, 4 * w)                         # 16 x 16
        self.up2 = conv(4 * w + 2 * w, 2 * w)
        self.up1 = conv(2 * w + w, w)
        self.out = nn.Conv2d(w, 2, 1)                           # 2 outputs per cell

    def forward(self, obs, mask):                               # obs (B, 6, 64, 64), mask (B, 64, 64)
        x = torch.cat([obs, mask[:, None]], dim=1)
        d1 = self.down1(x)
        d2 = self.down2(F.max_pool2d(d1, 2))
        d3 = self.down3(F.max_pool2d(d2, 2))
        u2 = self.up2(torch.cat([F.interpolate(d3, scale_factor=2), d2], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, scale_factor=2), d1], dim=1))
        return self.out(u1)                                     # logits (B, 2, 64, 64)

    @torch.no_grad()
    def rollout(self, obs0, masks, steps=6):
        """Feed each predicted picture back in to reach minute 30.

        obs0 (B, 6, 64, 64) -> predicted final burned fraction (B,)
        """
        obs = obs0.clone()
        for _ in range(steps):
            probs = torch.sigmoid(self(obs, masks))             # chances in 0..1
            obs = torch.cat([probs, obs[:, 2:]], dim=1)         # new fire channels, same landscape
        # expected fraction of cells burning or burned (they can't be both)
        return (obs[:, 0] + obs[:, 1]).clamp(max=1).mean(dim=(1, 2))


def load_jepa(path, device):
    """Load a trained JEPA checkpoint, building the right version (vector or spatial)."""
    ck = torch.load(path, map_location=device)
    action = ck.get("args", {}).get("action", "vector")        # older runs were all "vector"
    jepa = JEPA(action=action).to(device)
    jepa.load_state_dict(ck["model"])
    return jepa.eval()
