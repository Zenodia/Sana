# Sana Docker & Gradio — Setup Steps

Guide for image inference (Sana-1.6B), video inference (SANA-Video), long prompts, and calling Gradio from a remote machine.

---

## Prerequisites

- NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Docker
- Hugging Face account with licenses accepted for:
  - [google/shieldgemma-2b](https://huggingface.co/google/shieldgemma-2b) (image Gradio safety checker)
  - [google/gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) (text encoder)

---

## 1. Hugging Face token (runtime only)

Do **not** bake `HF_TOKEN` into `docker build`. Use a `.env` file on the host:

```bash
cp .env.example .env
# Edit .env:
# HF_TOKEN=hf_your_token_here
```

`.env` is gitignored.

---

## 2. Build the image

```bash
bash 0_docker_build.sh
```

No `HF_TOKEN` required at build time. First build can take a long time (mmcv compile; flash-attn is skipped in Docker for linear-attention image inference).

---

## 3. Image inference (Sana-1.6B)

### Gradio UI (port 7860)

```bash
bash 0_docker_run_gradio.sh
```

Open `http://localhost:7860` or the `gradio.live` share link from the terminal.

Default API endpoint: **`/run`**

### Batch inference (CLI in container)

```bash
bash 0_docker_run.sh
```

---

## 4. Video inference (SANA-Video)

Docs: [Video Inference](https://nvlabs.github.io/Sana/docs/sana_video_inference/#inference-sana-video)

### CLI (single mp4)

```bash
docker run --gpus all --ipc=host -it \
  -e HF_TOKEN -e HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}" \
  -v "$(pwd):/app" -w /app \
  sana \
  python app/sana_video_pipeline.py \
    --config configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml \
    --model_path hf://Efficient-Large-Model/SANA-Video_2B_480p/checkpoints/SANA_Video_2B_480p.pth \
    --save_path sana_video.mp4 \
    --prompt "A cat walking on grass, facing the camera."
```

### Gradio UI (port 7861)

```bash
bash 0_docker_run_video_gradio.sh
```

Loads models once at startup (several minutes first time). API endpoint: **`/run_video`**

The video app reads config from the yaml file only (`pyrallis.load`), so `--share` does not conflict with pyrallis CLI parsing.

| Mode  | Port | Gradio `api_name` |
|-------|------|-------------------|
| Image | 7860 | `/run`            |
| Video | 7861 | `/run_video`      |

Video uses a separate container run (heavy 2B video model). Rebuild the image after pulling repo updates so `inference_video_scripts/` is included:

```bash
bash 0_docker_build.sh
```

---

## 5. Remote machine — call Gradio API

On the **client** machine (not the GPU server):

```bash
pip install gradio_client
```

### Image

```bash
python scripts/gradio_remote_client.py \
  --url https://YOUR-SPACE.gradio.live \
  --mode image \
  --prompt "a cyberpunk cat with a neon sign that says Sana" \
  --output out.png
```

Or with a prompt file:

```bash
python scripts/gradio_remote_client.py \
  --url http://YOUR_SERVER_IP:7860 \
  --mode image \
  --prompt-file long_scene.txt \
  --output out.png
```

### Video

```bash
python scripts/gradio_remote_client.py \
  --url http://YOUR_SERVER_IP:7861 \
  --mode video \
  --prompt-file your_prompt.txt \
  --output result.mp4 \
  --steps 50 \
  --cfg-scale 6 \
  --motion-score 10
```

Use the public `gradio.live` URL from `--share` or `http://SERVER_IP:PORT` on your LAN.

---

## 6. Long prompts

### Why short prompts work and long ones showed “Error”

Sampling could finish in the terminal (`19/19`) while Gradio still showed **Error** because:

1. **ShieldGemma safety** — very long raw text could break the checker (now uses a truncated copy for safety only).
2. **Text encoder limit** — ~300 tokens for user text after the CHI prefix; long prompts are trimmed/split automatically.
3. **Gradio `js=True` post-step** — removed from `app_sana.py`.

### Behavior

- Long prompts are fitted to the Gemma + CHI token budget.
- Default strategy: **`PROMPT_CHUNK_STRATEGY=last`** (keeps the last segment — good for story-style prompts).

Optional:

```bash
export PROMPT_CHUNK_STRATEGY=last   # last | first | merge
```

Same logic applies in the video Gradio app (`app_sana_video.py`).

### If Gradio still errors after 100% sampling

Ensure Spaces GPU queue is off in Docker (default):

```bash
export GRADIO_USE_SPACES_GPU=0
```

Restart the container after rebuilding `app_sana.py`.

---

## 7. Recommended Docker run flags

NVIDIA suggests for PyTorch workloads:

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 ...
```

The helper scripts use `--gpus all --ipc=host`.

---

## Quick reference

| Task              | Command                          |
|-------------------|----------------------------------|
| Build             | `bash 0_docker_build.sh`         |
| Image Gradio      | `bash 0_docker_run_gradio.sh`    |
| Image batch       | `bash 0_docker_run.sh`           |
| Video Gradio      | `bash 0_docker_run_video_gradio.sh` |
| Remote image API  | `scripts/gradio_remote_client.py --mode image` |
| Remote video API  | `scripts/gradio_remote_client.py --mode video` |
| Video CLI         | `python app/sana_video_pipeline.py` |

More detail: [docs/installation.md](docs/installation.md)
