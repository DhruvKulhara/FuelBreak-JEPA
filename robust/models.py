"""models.py - three models that guess how well a layout works, WITHOUT burning any fires.

All three see the same things:
  context  burn chance of each cell with no breaks (1 channel)
  land     height, fuel types, moisture, usual wind (9 channels, or 18 with all standard fuels)
  breaks   the layout (1 channel)
One pass answers "what happens on average over all possible fires?", which costs the
simulator 64 or more fires per layout.

  Jepa    predicts the LATENT of the burn-chance map with breaks; a small head reads off burned area
  Pixel   predicts that burn-chance map itself, cell by cell
  Direct  predicts only the final number: the plainest thing that could work

Why this JEPA has a 16 x 16 GRID of latents: the old one squeezed the whole map into a
single list of 192 numbers. A gap of one cell decides whether fire gets through, so the
model has to remember WHERE things are.
"""
import torch
import torch.nn.functional as F
from torch import nn

REST = 4                 # height, moisture and two wind numbers; the fuel types come on top


def make_inputs(context, height, fuel, weather, kinds=5):
    """Compact saved data -> context (B, 1, 64, 64) and land (B, kinds + 4, 64, 64).

    kinds = 5: our own fuel types. kinds = 14: the 13 standard types + "can't burn" (real maps).
    """
    B = len(height)
    hgt = (height - height.mean((1, 2), keepdim=True))[:, None] / 300.0
    fuels = F.one_hot(fuel.long(), kinds).permute(0, 3, 1, 2).float()
    ang = torch.deg2rad(weather[:, 2])
    flat = torch.stack([(weather[:, 0] - 0.07) / 0.03, weather[:, 1] / 12 * torch.sin(ang),
                        -weather[:, 1] / 12 * torch.cos(ang)], 1)
    return context[:, None], torch.cat([hgt, fuels, flat[:, :, None, None].expand(B, 3, 64, 64)], 1)


class Res(nn.Module):
    """Two 3x3 convolutions with a shortcut around them."""

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
                                 nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class Down(nn.Module):
    """64 x 64 picture -> 16 x 16 grid of c numbers. Looks at full detail before shrinking."""

    def __init__(self, cin, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, c // 4, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(c // 4, c // 2, 4, stride=2, padding=1), Res(c // 2),
                                 nn.Conv2d(c // 2, c, 4, stride=2, padding=1), Res(c))

    def forward(self, x):
        return self.net(x)


class Mixer(nn.Module):
    """Lets the 256 grid places exchange information: convolutions (near) + attention (far)."""

    def __init__(self, c, depth, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, 256, c) * 0.02)
        self.conv = nn.ModuleList([Res(c) for _ in range(depth)])
        self.att = nn.ModuleList([nn.TransformerEncoderLayer(c, heads, 2 * c, 0.0, "gelu", batch_first=True,
                                                            norm_first=True) for _ in range(depth)])

    def forward(self, x):
        B, C, H, W = x.shape
        for i, (conv, att) in enumerate(zip(self.conv, self.att)):
            t = conv(x).flatten(2).transpose(1, 2)
            x = att(t + self.pos if i == 0 else t).transpose(1, 2).view(B, C, H, W)
        return x


def sigreg(z, num_proj=256, knots=17):
    """SIGReg (from le-wm): pushes latents towards a bell curve so they cannot all become equal."""
    t = torch.linspace(0, 3, knots, device=z.device)
    w = torch.full((knots,), 2 * 3 / (knots - 1), device=z.device)
    w[[0, -1]] /= 2
    phi = torch.exp(-t.square() / 2)
    A = F.normalize(torch.randn(z.shape[-1], num_proj, device=z.device), dim=0)
    x = (z @ A)[..., None] * t
    err = (x.cos().mean(0) - phi).square() + x.sin().mean(0).square()
    return (err @ (w * phi)).mean() * z.shape[0]


class Jepa(nn.Module):
    def __init__(self, c=128, zdim=32, depth=4, kinds=5):
        super().__init__()
        self.kinds = kinds
        self.encoder = nn.Sequential(Down(1, c), nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, zdim, 1))
        self.action = Down(kinds + REST + 1, c)               # landscape + breaks
        self.lift = nn.Conv2d(zdim, c, 1)
        self.mix = Mixer(c, depth)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, zdim, 1))
        # reads the burned share of each 4 x 4 block off the latents; trained separately (train.py).
        # It also sees neighbouring places: a first version that saw one place at a time read
        # burned area worse than a straight-line fit did (6.3 vs 3.7 points of error).
        self.readout = nn.Sequential(nn.Conv2d(zdim, 64, 3, padding=1), nn.GELU(), Res(64), Res(64),
                                     nn.Conv2d(64, 1, 1))

    def encode(self, burn_map):
        return self.encoder(burn_map * 2 - 1)

    def predict(self, z, land, breaks):
        """Latent of the no-breaks map + layout -> latent of the map with breaks."""
        return z + self.out(self.mix(self.lift(z) + self.action(torch.cat([land, breaks], 1))))

    def forward(self, context, land, breaks):
        return torch.sigmoid(self.readout(self.predict(self.encode(context), land, breaks))).mean((1, 2, 3))

    def loss(self, context, land, breaks, target, lam=0.05):
        z1 = self.encode(target)
        pred = self.predict(self.encode(context), land, breaks)
        err = (pred - z1).pow(2).mean()
        flat = z1.permute(0, 2, 3, 1).flatten(0, 2)      # one row per grid place
        pick = flat[torch.randperm(len(flat), device=flat.device)[:512]]
        reg = sigreg(pick.float())
        return err + lam * reg, {"pred": err.item(), "sigreg": reg.item(), "spread": flat.std(0).mean().item()}


class Pixel(nn.Module):
    """Same body as the JEPA, but it draws the full map, with shortcuts that carry fine detail."""

    def __init__(self, c=128, depth=4, kinds=5):
        super().__init__()
        self.kinds = kinds
        self.a = nn.Sequential(nn.Conv2d(kinds + REST + 2, c // 4, 3, padding=1), nn.GELU())
        self.b = nn.Sequential(nn.Conv2d(c // 4, c // 2, 4, stride=2, padding=1), Res(c // 2))
        self.c = nn.Sequential(nn.Conv2d(c // 2, c, 4, stride=2, padding=1), Res(c))
        self.mix = Mixer(c, depth)
        self.up1 = nn.Conv2d(c + c // 2, c // 2, 3, padding=1)
        self.up2 = nn.Conv2d(c // 2 + c // 4, c // 4, 3, padding=1)
        self.last = nn.Conv2d(c // 4, 1, 1)

    def draw(self, context, land, breaks):
        a = self.a(torch.cat([context, land, breaks], 1))
        b = self.b(a)
        x = self.mix(self.c(b))
        x = F.gelu(self.up1(torch.cat([F.interpolate(x, scale_factor=2), b], 1)))
        return self.last(F.gelu(self.up2(torch.cat([F.interpolate(x, scale_factor=2), a], 1))))

    def forward(self, context, land, breaks):
        return torch.sigmoid(self.draw(context, land, breaks)).mean((1, 2, 3))

    def loss(self, context, land, breaks, target):
        l = F.binary_cross_entropy_with_logits(self.draw(context, land, breaks), target)
        return l, {"bce": l.item()}


class Direct(nn.Module):
    """Same body again, but its only output is the average burned share."""

    def __init__(self, c=128, depth=4, kinds=5):
        super().__init__()
        self.kinds = kinds
        self.down, self.mix = Down(kinds + REST + 2, c), Mixer(c, depth)
        self.last = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, 1, 1))

    def forward(self, context, land, breaks):
        return torch.sigmoid(self.last(self.mix(self.down(torch.cat([context, land, breaks], 1)))).mean((1, 2, 3)))

    def loss(self, context, land, breaks, target):
        l = (self(context, land, breaks) - target.mean((1, 2, 3))).pow(2).mean() * 1000
        return l, {"mse_x1000": l.item()}


MODELS = {"jepa": Jepa, "pixel": Pixel, "direct": Direct}
