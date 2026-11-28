#!/usr/bin/env python
"""Text-to-image portrait generator (SDXL, RealVisXL V5.0). Run with .venv/bin/python."""
import argparse, os
os.environ.setdefault("HF_HOME", "/opt/tutor/models")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler

NEG = ("open mouth, teeth, glasses, hat, headset, microphone, hands, tilted head, looking away, "
       "text, watermark, border, cartoon, anime, 3d render, cgi, airbrushed, plastic skin, heavy makeup, "
       "harsh shadows, asymmetric eyes, deformed, blurry, cropped head, hair over eyes, jewelry, "
       "illustration, painting, closeup, extreme close-up")

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", required=True)
ap.add_argument("--negative", default=NEG)
ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--steps", type=int, default=35)
ap.add_argument("--cfg", type=float, default=5.0)
ap.add_argument("--size", type=int, default=1024)
ap.add_argument("--final", type=int, default=512, help="downscaled size (0=skip)")
ap.add_argument("--out", default="out/name", help="prefix; writes <prefix>_s<seed>.png (final size)")
ap.add_argument("--model", default="SG161222/RealVisXL_V5.0")
a = ap.parse_args()

pipe = StableDiffusionXLPipeline.from_pretrained(a.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for s in a.seeds:
    img = pipe(a.prompt, negative_prompt=a.negative, num_inference_steps=a.steps, guidance_scale=a.cfg,
               width=a.size, height=a.size, generator=torch.Generator("cuda").manual_seed(s)).images[0]
    if a.final:
        img = img.resize((a.final, a.final), __import__("PIL.Image").Image.LANCZOS)
    p = f"{a.out}_s{s}.png"; img.save(p); print(p, flush=True)
