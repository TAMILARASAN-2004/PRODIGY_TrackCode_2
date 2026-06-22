import io
import os
import time
import logging
from pathlib import Path
from datetime import datetime

import streamlit as st
from PIL import Image

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Task-02 · AI Image Generator",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — dark, minimal, distinct style
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    html, body { background-color: #0d0d1f; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="gen-header">
        <h1>🎨 AI Image Generator</h1>
        <p>Task-02 · Generate images from text</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Sidebar — Settings
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    backend = st.selectbox(
        "Backend model",
        ["stable_diffusion", "dalle_mini"],
        format_func=lambda x: {
            "stable_diffusion": "🖥️ Stable Diffusion (local)",
            "dalle_mini": "☁️ DALL-E Mini (API)",
        }[x],
        help="Stable Diffusion runs locally (needs GPU or fast CPU). DALL-E Mini calls the Hugging Face API.",
    )

    st.divider()

    if backend == "stable_diffusion":
        st.markdown("**Stable Diffusion options**")
        model_id = st.selectbox(
            "Model",
            [
                "runwayml/stable-diffusion-v1-5",
                "stabilityai/stable-diffusion-2-1",
                "CompVis/stable-diffusion-v1-4",
            ],
            help="First run will download the model (~4 GB).",
        )
        num_inference_steps = st.slider("Inference steps", 10, 75, 30, 5,
            help="More steps → higher quality, but slower.")
        guidance_scale = st.slider("Guidance scale", 1.0, 20.0, 7.5, 0.5,
            help="How closely the image follows the prompt. 7–9 is a good range.")
        width  = st.select_slider("Width",  options=[256, 384, 512, 640, 768], value=512)
        height = st.select_slider("Height", options=[256, 384, 512, 640, 768], value=512)
        seed   = st.number_input("Seed (0 = random)", min_value=0, max_value=2**31-1, value=0,
            help="Same seed + prompt = same image. Set to 0 for random each time.")
        seed = None if seed == 0 else seed
        negative_prompt = st.text_area(
            "Negative prompt",
            value="blurry, low quality, distorted, deformed, ugly, bad anatomy",
            height=80,
            help="Describe what you do NOT want in the image.",
        )
    else:
        st.markdown("**DALL-E Mini options**")
        hf_token = st.text_input(
            "Hugging Face API token",
            type="password",
            value=os.environ.get("HF_TOKEN", ""),
            help="Get a free token at https://huggingface.co/settings/tokens",
        )
        st.info("DALL-E Mini outputs are 256×256 and may take 30–60 s for the model to warm up on the server.")

    st.divider()
    num_images = st.slider("Number of images", 1, 4, 1, 1)
    output_dir = st.text_input("Save folder", value="outputs")

# ─────────────────────────────────────────────
# Sample prompts
# ─────────────────────────────────────────────
SAMPLE_PROMPTS = [
    "A majestic snow-capped mountain at golden hour, photorealistic, 8K",
    "A futuristic cyberpunk city street at night with neon lights and rain reflections",
    "A cat astronaut floating in space, wearing a spacesuit, digital art",
    "An ancient enchanted forest with glowing mushrooms and fairy lights, fantasy art",
    "A serene Japanese tea garden in spring, cherry blossoms, watercolor style",
    "Portrait of a robot philosopher deep in thought, oil painting style",
]

st.markdown("#### 💡 Sample prompts — click to use")
cols = st.columns(3)
for i, sp in enumerate(SAMPLE_PROMPTS):
    with cols[i % 3]:
        if st.button(sp[:50] + "…" if len(sp) > 50 else sp, key=f"sp_{i}"):
            st.session_state["prompt_value"] = sp

# ─────────────────────────────────────────────
# Main prompt input
# ─────────────────────────────────────────────
st.markdown("#### ✏️ Your prompt")
prompt = st.text_area(
    "Describe the image you want to create",
    value=st.session_state.get("prompt_value", "A beautiful sunset over a mountain lake, photorealistic"),
    height=100,
    placeholder="e.g. A majestic dragon flying over a medieval castle, dramatic lighting, 4K",
    label_visibility="collapsed",
)

# ─────────────────────────────────────────────
# Generate button
# ─────────────────────────────────────────────
col_btn, col_tip = st.columns([2, 5])
with col_btn:
    generate_clicked = st.button("✨ Generate", type="primary", use_container_width=True)

with col_tip:
    st.caption("Tip: Be descriptive — include style, lighting, mood, and subject details for best results.")

# ─────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────
if generate_clicked:
    if not prompt.strip():
        st.warning("Please enter a prompt first.")
    else:
        with st.spinner(f"Generating {num_images} image(s) with {backend.replace('_', ' ')}…"):
            try:
                from image_generator import (
                    StableDiffusionGenerator,
                    DalleMiniGenerator,
                    save_images,
                )

                start_time = time.time()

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
                else:
                    gen = DalleMiniGenerator(hf_token=hf_token if hf_token else None)
                    images = []
                    for _ in range(num_images):
                        imgs = gen.generate(prompt=prompt)
                        images.extend(imgs)

                elapsed = time.time() - start_time
                paths   = save_images(images, prompt, output_dir)

                st.success(f"✅ Generated {len(images)} image(s) in {elapsed:.1f}s — saved to `{output_dir}/`")

                # Display in grid
                st.markdown("#### 🖼️ Generated images")
                display_cols = st.columns(min(len(images), 4))
                for idx, (img, path) in enumerate(zip(images, paths)):
                    with display_cols[idx % 4]:
                        st.image(img, use_column_width=True, caption=f"Sample {idx + 1}")

                        # Download button
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        st.download_button(
                            label="⬇ Download",
                            data=buf.getvalue(),
                            file_name=Path(path).name,
                            mime="image/png",
                            key=f"dl_{idx}",
                        )

                # Metadata
                meta = {
                    "prompt": prompt,
                    "backend": backend,
                    "num_images": len(images),
                    "elapsed_seconds": round(elapsed, 2),
                }
                if backend == "stable_diffusion":
                    meta.update({
                        "model": model_id,
                        "steps": num_inference_steps,
                        "guidance_scale": guidance_scale,
                        "resolution": f"{width}×{height}",
                        "seed": seed if seed else "random",
                    })

                with st.expander("📋 Generation metadata"):
                    meta_lines = "\n".join(f"{k:<22}: {v}" for k, v in meta.items())
                    st.code(meta_lines, language="text")

            except ImportError as e:
                st.error(
                    f"Missing dependency: {e}\n\n"
                    "Run: `pip install -r requirements.txt`"
                )
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.exception(e)

with st.expander("📖 How does this work?"):
    st.markdown(
        """
        Stable Diffusion (local) and DALL-E Mini (Hugging Face API) generate images from your text prompt.

        Use the sidebar to choose the backend and tune quality/speed parameters, then click **Generate**.
        """
    )

