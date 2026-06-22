import os
import io
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime

import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Backend 1: Stable Diffusion (local)
# ─────────────────────────────────────────────
class StableDiffusionGenerator:

    DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"

    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.model_id = model_id
        self.pipe = None                # Loaded lazily

    def _load_pipeline(self):
        """Load the Stable Diffusion pipeline (only once)."""
        if self.pipe is not None:
            return

        import torch
        from diffusers import StableDiffusionPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if device == "cuda" else torch.float32

        logger.info(f"Loading Stable Diffusion on {device} (dtype={dtype}) …")
        logger.info("  First run downloads ~4 GB — this may take a few minutes.")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        )
        self.pipe = self.pipe.to(device)

        # Memory optimisation (no quality loss)
        self.pipe.enable_attention_slicing()
        logger.info("  Pipeline ready.")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, distorted, deformed",
        num_images: int = 1,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        seed: int | None = None,
    ) -> list[Image.Image]:
        import torch

        self._load_pipeline()

        generator = None
        if seed is not None:
            device = next(self.pipe.unet.parameters()).device
            generator = torch.Generator(device=device).manual_seed(seed)

        logger.info(f"Generating {num_images} image(s) — steps={num_inference_steps} …")
        start = time.time()

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_images_per_prompt=num_images,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        )

        elapsed = time.time() - start
        logger.info(f"  Generated in {elapsed:.1f}s ({elapsed/num_images:.1f}s per image)")

        return result.images


# ─────────────────────────────────────────────
# Backend 2: DALL-E Mini (Hugging Face API)
# ─────────────────────────────────────────────
class DalleMiniGenerator:
    

    # DALL-E Mini hosted on HF Inference API
    API_URL = "https://api-inference.huggingface.co/models/dalle-mini/dalle-mini"

    def __init__(self, hf_token: str | None = None):
        self.token = hf_token or os.environ.get("HF_TOKEN", "")
        if not self.token:
            logger.warning(
                "No HF_TOKEN provided — API calls may be rate-limited. "
                "Set HF_TOKEN env variable or pass hf_token='hf_...' to the constructor."
            )

    def generate(
        self,
        prompt: str,
        num_images: int = 1,
        max_retries: int = 5,
        retry_delay: float = 20.0,
    ) -> list[Image.Image]:
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        payload = {"inputs": prompt, "options": {"num_images": num_images}}
        images = []

        for attempt in range(1, max_retries + 1):
            logger.info(f"Calling DALL-E Mini API (attempt {attempt}/{max_retries}) …")
            response = requests.post(self.API_URL, headers=headers, json=payload, timeout=120)

            if response.status_code == 200:
                # Response is raw bytes of one image
                img = Image.open(io.BytesIO(response.content)).convert("RGB")
                images.append(img)
                logger.info("  Image received.")
                break

            elif response.status_code == 503:
                # Model loading — wait and retry
                logger.info(f"  Model warming up — retrying in {retry_delay}s …")
                time.sleep(retry_delay)

            else:
                logger.error(f"  API error {response.status_code}: {response.text}")
                break

        return images

def save_images(
    images: list[Image.Image],
    prompt: str,
    output_dir: str = "outputs",
) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Safe filename from first 40 chars of prompt
    safe = "".join(c if c.isalnum() or c in " _-" else "" for c in prompt[:40])
    safe = safe.strip().replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    paths = []
    for i, img in enumerate(images):
        fname = f"{safe}_{timestamp}_{i+1}.png"
        path  = out / fname
        img.save(path)
        logger.info(f"  Saved → {path}")
        paths.append(str(path))

    return paths


def display_grid(
    images: list[Image.Image],
    prompt: str,
    save_path: str | None = None,
):
    n = len(images)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(cols * 4, rows * 4 + 0.8))
    fig.patch.set_facecolor("#1a1a2e")
    gs  = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.08, wspace=0.04)

    for idx, img in enumerate(images):
        ax = fig.add_subplot(gs[idx // cols, idx % cols])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"Sample {idx + 1}", color="#a0a0c0", fontsize=9)

    # Hide unused subplots
    for idx in range(n, rows * cols):
        fig.add_subplot(gs[idx // cols, idx % cols]).axis("off")

    # Wrap long prompts
    wrapped = "\n".join(prompt[i:i+80] for i in range(0, len(prompt), 80))
    fig.suptitle(f'"{wrapped}"', color="#e0e0ff", fontsize=11, wrap=True, y=0.02)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Grid saved → {save_path}")

    plt.show()
    plt.close(fig)

def generate_and_save(
    prompt: str,
    backend: str = "stable_diffusion",
    num_images: int = 1,
    output_dir: str = "outputs",
    show_grid: bool = True,
    # Stable Diffusion specific
    model_id: str = StableDiffusionGenerator.DEFAULT_MODEL,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    negative_prompt: str = "blurry, low quality, distorted",
    width: int = 512,
    height: int = 512,
    seed: int | None = None,
    # DALL-E Mini specific
    hf_token: str | None = None,
) -> list[str]:
    logger.info(f"Backend: {backend}")
    logger.info(f"Prompt : {prompt!r}")

    if backend == "stable_diffusion":
        gen = StableDiffusionGenerator(model_id=model_id)
        images = gen.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_images=num_images,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=seed,
        )
    elif backend == "dalle_mini":
        gen = DalleMiniGenerator(hf_token=hf_token)
        images = []
        for _ in range(num_images):
            imgs = gen.generate(prompt=prompt, num_images=1)
            images.extend(imgs)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Choose 'stable_diffusion' or 'dalle_mini'.")

    if not images:
        logger.error("No images were generated.")
        return []

    paths = save_images(images, prompt, output_dir)

    if show_grid:
        grid_path = str(Path(output_dir) / f"grid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        display_grid(images, prompt, save_path=grid_path)
        paths.append(grid_path)

    return paths


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Generate images from text prompts using pre-trained models")
    p.add_argument("--prompt",       required=True,                         help="Text prompt for image generation")
    p.add_argument("--backend",      default="stable_diffusion",            choices=["stable_diffusion", "dalle_mini"],
                                                                             help="Model backend to use")
    p.add_argument("--num_images",   type=int, default=1,                   help="Number of images to generate")
    p.add_argument("--output_dir",   default="outputs",                     help="Directory to save generated images")
    p.add_argument("--steps",        type=int, default=30,                  help="[SD] Inference steps (more = higher quality)")
    p.add_argument("--guidance",     type=float, default=7.5,               help="[SD] Guidance scale (how closely to follow prompt)")
    p.add_argument("--negative",     default="blurry, low quality",         help="[SD] Negative prompt (what to avoid)")
    p.add_argument("--width",        type=int, default=512,                 help="[SD] Image width (multiple of 8)")
    p.add_argument("--height",       type=int, default=512,                 help="[SD] Image height (multiple of 8)")
    p.add_argument("--seed",         type=int, default=None,                help="[SD] Random seed for reproducibility")
    p.add_argument("--model_id",     default=StableDiffusionGenerator.DEFAULT_MODEL,
                                                                             help="[SD] HuggingFace model ID")
    p.add_argument("--hf_token",     default=None,                          help="[DALL-E Mini] Hugging Face API token")
    p.add_argument("--no_display",   action="store_true",                   help="Skip the matplotlib grid display")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    paths = generate_and_save(
        prompt=args.prompt,
        backend=args.backend,
        num_images=args.num_images,
        output_dir=args.output_dir,
        show_grid=not args.no_display,
        model_id=args.model_id,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        negative_prompt=args.negative,
        width=args.width,
        height=args.height,
        seed=args.seed,
        hf_token=args.hf_token,
    )

    print("\n=== Done ===")
    for p in paths:
        print(f"  {p}")
