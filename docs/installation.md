# Installation

## Requirements

- Python >= 3.10.0 (Recommend to use [Anaconda](https://www.anaconda.com/download/#linux) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html))
- [PyTorch >= 2.5.1+cu12.4](https://pytorch.org/)

## Quick Install

```bash
git clone https://github.com/NVlabs/Sana.git
cd Sana

bash ./environment_setup.sh sana
# or you can install each components step by step following environment_setup.sh
```

## Hardware Requirements

| Model | VRAM Required |
|-------|---------------|
| Sana-0.6B | 9GB |
| Sana-1.6B | 12GB |
| 4-bit Quantized | < 8GB |

!!! Note
    All the tests are done on A100 GPUs. Different GPU versions may vary.

## Diffusers Installation

To use Sana with `diffusers`, make sure to upgrade to the latest version:

```bash
pip install git+https://github.com/huggingface/diffusers
```

## Quick Start with Diffusers

```python
import torch
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained(
    "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")

pipe.vae.to(torch.bfloat16)
pipe.text_encoder.to(torch.bfloat16)

prompt = 'a cyberpunk cat with a neon sign that says "Sana"'
image = pipe(
    prompt=prompt,
    height=1024,
    width=1024,
    guidance_scale=4.5,
    num_inference_steps=20,
    generator=torch.Generator(device="cuda").manual_seed(42),
)[0]

image[0].save("sana.png")
```

## Optional: Docker

Inference-only image (uses `environment_setup.sh sana` with Python 3.11 during build):

```bash
# 1) Build (no HF token needed)
bash 0_docker_build.sh

# 2) Runtime token — copy .env.example to .env and set HF_TOKEN=hf_...
cp .env.example .env
# Accept licenses on huggingface.co for google/shieldgemma-2b and google/gemma-2-2b-it

# 3) Run (scripts load .env automatically)
bash 0_docker_run_gradio.sh    # Image Gradio UI on port 7860
bash 0_docker_run.sh           # batch image inference

# SANA-Video Gradio (port 7861, api /run_video) — see Video Inference docs
bash 0_docker_run_video_gradio.sh

# Remote machine: call Gradio API (image or video)
pip install gradio_client
python scripts/gradio_remote_client.py --url http://SERVER:7860 --mode image --prompt "a cat"
python scripts/gradio_remote_client.py --url http://SERVER:7861 --mode video --prompt-file scene.txt -o out.mp4
```

Long prompts in the image UI are trimmed to the Gemma+CHI token budget (`PROMPT_CHUNK_STRATEGY=last|first|merge`). If Gradio shows "Error" but the terminal reaches 100% sampling, restart with `GRADIO_USE_SPACES_GPU=0` (default in Docker).

## Next Steps

- [Model Zoo](model_zoo.md) - Choose your model
- [SANA-Sprint](sana_sprint.md) - Fast inference mode with 1-4 steps generations
- [SANA-Video](sana_video.md) - Video Gen with Linear Attention and Linear Block KV-Cache
