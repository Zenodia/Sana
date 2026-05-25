#!/usr/bin/env python
# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""Single-prompt SANA-Video CLI (see https://nvlabs.github.io/Sana/docs/sana_video_inference/)."""

from __future__ import annotations

import argparse

from inference_video_scripts.inference_sana_video import run_single_video


def main():
    parser = argparse.ArgumentParser(description="SANA-Video text-to-video inference")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml",
        help="Video model config yaml",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="hf://Efficient-Large-Model/SANA-Video_2B_480p/checkpoints/SANA_Video_2B_480p.pth",
        help="Checkpoint path or hf:// URI",
    )
    parser.add_argument("--save_path", type=str, default="sana_video.mp4", help="Output mp4 path")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt")
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--step", type=int, default=None, help="Sampling steps (-1 = config default)")
    parser.add_argument("--motion_score", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=16)
    args = parser.parse_args()

    extra = {"motion_score": args.motion_score, "seed": args.seed, "fps": args.fps}
    if args.cfg_scale is not None:
        extra["cfg_scale"] = args.cfg_scale
    if args.step is not None:
        extra["step"] = args.step

    out = run_single_video(
        config_path=args.config,
        model_path=args.model_path,
        prompt=args.prompt,
        save_path=args.save_path,
        **extra,
    )
    print(f"[Sana-Video] Saved to {out}")


if __name__ == "__main__":
    main()
