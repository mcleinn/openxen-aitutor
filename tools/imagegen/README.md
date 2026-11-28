# imagegen
SDXL photoreal portraits (RealVisXL V5.0, fp16, ~7 GB VRAM). Models cached in /opt/tutor/models (HF_HOME).

    export HF_HOME=/opt/tutor/models HF_HUB_DISABLE_XET=1
    .venv/bin/python generate.py --out out/name --seeds 1 2 3 4 5 6 7 8 --prompt "RAW photo, head and shoulders portrait of ..."

Defaults: 1024x1024, 35 steps, cfg 5, DPM++ SDE Karras, negative prompt for portraits, downscaled to 512 (LANCZOS).
Writes out/<name>_s<seed>.png; `.venv/bin/python sheet.py <name>` makes out/sheet_<name>.jpg (contact sheet).
Prompt is truncated at 77 CLIP tokens (keep key terms early). Set up with `/opt/tutor/bin/uv sync` in this folder. Only needed to make new tutor portraits.
