# PC setup (WSL2 Ubuntu, RTX 5070)
Python 3.10 is required: SimFire's pinned dependencies don't support 3.12+.

    sudo apt install -y build-essential libfreetype-dev pkg-config libjpeg-dev zlib1g-dev libsdl2-dev
    uv venv --python 3.10 .venv && source .venv/bin/activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    CFLAGS="-std=gnu17" uv pip install simfire    # old reportlab breaks under C23
    CFLAGS="-std=gnu89" uv pip install --reinstall --no-cache noise==1.2.2   # fixes 'undefined symbol: grad2'
