#!/usr/bin/env python
# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""Gradio UI for SANA-Video with api_name=run_video for remote clients."""

from __future__ import annotations

import argparse
import os
import traceback
import uuid

import gradio as gr
import pyrallis
import torch

from app.prompt_utils import fit_prompt_for_inference, max_user_prompt_tokens, split_prompt_chunks
from inference_video_scripts.inference_sana_video import (
    SanaInference,
    generate_video_cached,
    setup_video_models,
)

DEMO_PORT = int(os.getenv("SANA_VIDEO_DEMO_PORT", "7861"))
VIDEO_CONFIG = os.getenv(
    "SANA_VIDEO_CONFIG",
    "configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml",
)
VIDEO_MODEL = os.getenv(
    "SANA_VIDEO_MODEL",
    "hf://Efficient-Large-Model/SANA-Video_2B_480p/checkpoints/SANA_Video_2B_480p.pth",
)
PROMPT_CHUNK_STRATEGY = os.getenv("PROMPT_CHUNK_STRATEGY", "last")

_VIDEO_ARGS: SanaInference | None = None
_VIDEO_TOKENIZER = None


def parse_launch_args():
    """Gradio launcher flags only (--share). Do not pass these to pyrallis."""
    parser = argparse.ArgumentParser(description="SANA-Video Gradio")
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    return parser.parse_args()


def init_video_models() -> None:
    """Load config from yaml (not sys.argv) so --share does not break pyrallis."""
    global _VIDEO_ARGS
    if _VIDEO_ARGS is not None:
        return
    print("[Sana-Video] Loading models (first start may take several minutes)...")
    with open(VIDEO_CONFIG, encoding="utf-8") as f:
        _VIDEO_ARGS = pyrallis.load(SanaInference, f)
    _VIDEO_ARGS.model_path = VIDEO_MODEL
    _VIDEO_ARGS.config = VIDEO_CONFIG
    setup_video_models(_VIDEO_ARGS)
    print("[Sana-Video] Models ready.")


def _prepare_video_prompt(raw_prompt: str) -> str:
    global _VIDEO_TOKENIZER
    if not raw_prompt or _VIDEO_ARGS is None:
        return raw_prompt or ""
    chi = _VIDEO_ARGS.text_encoder.chi_prompt
    max_len = _VIDEO_ARGS.text_encoder.model_max_length
    if _VIDEO_TOKENIZER is None:
        from diffusion.model.builder import get_tokenizer_and_text_encoder

        _VIDEO_TOKENIZER, _ = get_tokenizer_and_text_encoder(
            name=_VIDEO_ARGS.text_encoder.text_encoder_name, device="cpu"
        )
    tokenizer = _VIDEO_TOKENIZER
    chunks = split_prompt_chunks(raw_prompt, tokenizer, chi, max_len)
    if len(chunks) <= 1:
        fitted, trimmed = fit_prompt_for_inference(raw_prompt, tokenizer, chi, max_len)
        if trimmed:
            limit = max_user_prompt_tokens(tokenizer, chi, max_len)
            print(f"[Sana-Video] Prompt trimmed to {limit} tokens ({len(fitted)} chars).")
        return fitted
    if PROMPT_CHUNK_STRATEGY == "first":
        chosen = chunks[0]
    elif PROMPT_CHUNK_STRATEGY == "merge":
        chosen = "; ".join(chunks)
        chosen, _ = fit_prompt_for_inference(chosen, tokenizer, chi, max_len)
    else:
        chosen = chunks[-1]
    print(f"[Sana-Video] Long prompt: using '{PROMPT_CHUNK_STRATEGY}' segment ({len(chosen)} chars).")
    return chosen


def generate_video(
    prompt: str,
    cfg_scale: float = 6.0,
    steps: int = 50,
    motion_score: int = 10,
    seed: int = 0,
):
    try:
        if _VIDEO_ARGS is None:
            raise RuntimeError("Video model is not loaded.")
        fitted = _prepare_video_prompt((prompt or "").strip())
        print(f"[Sana-Video] prompt ({len(fitted)} chars): {fitted[:200]}...")

        out_dir = os.path.join("output", "gradio_video")
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f"{uuid.uuid4().hex}.mp4")

        _VIDEO_ARGS.cfg_scale = cfg_scale
        _VIDEO_ARGS.step = steps
        _VIDEO_ARGS.motion_score = motion_score
        _VIDEO_ARGS.seed = seed

        path = generate_video_cached(_VIDEO_ARGS, fitted, save_path)
        return path
    except Exception:
        traceback.print_exc()
        raise


DESCRIPTION = """
<p><b>SANA-Video</b> text-to-video (480p). Long prompts are trimmed to the text-encoder token budget.</p>
<p>Remote API: <code>api_name="/run_video"</code> — use <code>scripts/gradio_remote_client.py --mode video</code>.</p>
<p>Docs: <a href="https://nvlabs.github.io/Sana/docs/sana_video_inference/">Video Inference</a></p>
"""

with gr.Blocks(title="Sana-Video") as demo:
    gr.Markdown(DESCRIPTION)
    prompt = gr.Textbox(label="Prompt", lines=4, placeholder="Describe your video...")
    video_out = gr.Video(label="Result", height=480)
    with gr.Accordion("Advanced", open=False):
        cfg_scale = gr.Slider(1, 12, value=6, step=0.5, label="CFG scale")
        steps = gr.Slider(10, 80, value=50, step=1, label="Sampling steps")
        motion_score = gr.Slider(0, 30, value=10, step=1, label="Motion score")
        seed = gr.Number(value=0, precision=0, label="Seed")

    gr.Button("Run", variant="primary").click(
        fn=generate_video,
        inputs=[prompt, cfg_scale, steps, motion_score, seed],
        outputs=video_out,
        api_name="run_video",
    )

if __name__ == "__main__":
    launch_args = parse_launch_args()
    if torch.cuda.is_available():
        init_video_models()
    else:
        print("[Sana-Video] CUDA not available; UI will error on Run.")
    demo.queue(max_size=4).launch(
        server_name="0.0.0.0",
        server_port=DEMO_PORT,
        share=launch_args.share,
    )
