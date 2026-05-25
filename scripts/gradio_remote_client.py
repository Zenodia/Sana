#!/usr/bin/env python3
# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""
Call a Sana Gradio server from another machine.

  # Image (Sana-1.6B app on port 7860 / gradio.live URL)
  pip install gradio_client
  python scripts/gradio_remote_client.py \\
    --url https://YOUR-SPACE.gradio.live \\
    --mode image \\
    --prompt "a cyberpunk cat with a neon sign that says Sana"

  # Video (Sana-Video app on port 7861, api run_video)
  python scripts/gradio_remote_client.py \\
    --url http://SERVER_IP:7861 \\
    --mode video \\
    --prompt-file my_scene.txt \\
    --output out.mp4
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys


def _load_prompt(args) -> str:
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            return f.read().strip()
    if args.prompt:
        return args.prompt.strip()
    raise SystemExit("Provide --prompt or --prompt-file")


def main():
    parser = argparse.ArgumentParser(description="Remote client for Sana Gradio apps")
    parser.add_argument("--url", required=True, help="Gradio server URL (share link or http://host:port)")
    parser.add_argument("--mode", choices=("image", "video"), default="image")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--prompt-file", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="Save path (default: ./sana_output.png or .mp4)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=4.5)
    parser.add_argument("--pag-scale", type=float, default=1.0)
    parser.add_argument("--motion-score", type=int, default=10)
    args = parser.parse_args()

    try:
        from gradio_client import Client
    except ImportError:
        print("Install gradio_client:  pip install gradio_client", file=sys.stderr)
        raise SystemExit(1) from None

    prompt = _load_prompt(args)
    client = Client(args.url)
    print(f"Connected to {args.url}")
    print(client.view_api(return_format="str")[:2000])

    if args.mode == "image":
        result = client.predict(
            prompt,
            "",
            "(No style)",
            False,
            1,
            args.seed,
            args.height,
            args.width,
            args.cfg_scale,
            args.pag_scale,
            args.steps,
            True,
            api_name="/run",
        )
        gallery, out_seed = result
        if not gallery:
            raise RuntimeError(f"Empty gallery result: {result}")
        src = gallery[0] if isinstance(gallery[0], str) else gallery[0].get("image", gallery[0])
        out = args.output or "sana_output.png"
        shutil.copy(src, out)
        print(f"Saved image to {out} (seed={out_seed})")
    else:
        result = client.predict(
            prompt,
            args.cfg_scale,
            args.steps,
            args.motion_score,
            args.seed,
            api_name="/run_video",
        )
        out = args.output or "sana_output.mp4"
        if isinstance(result, str) and os.path.isfile(result):
            shutil.copy(result, out)
        else:
            with open(out, "wb") as f:
                if hasattr(result, "read"):
                    f.write(result.read())
                else:
                    raise RuntimeError(f"Unexpected video result type: {type(result)}")
        print(f"Saved video to {out}")


if __name__ == "__main__":
    main()
