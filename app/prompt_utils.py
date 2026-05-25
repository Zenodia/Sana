# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""Trim prompts to tokenizer limits (CHI + Gemma text encoder, ShieldGemma safety)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# ShieldGemma safety template adds ~200 tokens; cap user text for the checker.
DEFAULT_SAFETY_USER_MAX_TOKENS = 512


def _encode_len(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def truncate_to_tokens(text: str, tokenizer, max_tokens: int) -> Tuple[str, bool]:
    """Keep the start of the prompt up to max_tokens (sentence-aware when possible)."""
    text = text.strip()
    if max_tokens <= 0 or not text:
        return text, False

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text, False

    truncated_ids = token_ids[:max_tokens]
    truncated = tokenizer.decode(truncated_ids, skip_special_tokens=True)

    # Prefer breaking at the last sentence end inside the truncated span.
    for sep in (". ", ".\n", "! ", "? ", "\n"):
        idx = truncated.rfind(sep)
        if idx > len(truncated) // 3:
            truncated = truncated[: idx + 1].strip()
            break

    return truncated, True


def max_user_prompt_tokens(
    tokenizer,
    chi_prompt: Optional[List[str]],
    model_max_length: int,
    reserve: int = 2,
) -> int:
    """Tokens available for the user prompt after CHI prefix (matches sana_pipeline)."""
    if not chi_prompt:
        return max(1, model_max_length - reserve)
    chi = "\n".join(chi_prompt)
    chi_tokens = _encode_len(tokenizer, chi)
    return max(1, model_max_length - reserve - chi_tokens)


def fit_prompt_for_inference(
    prompt: str,
    tokenizer,
    chi_prompt: Optional[List[str]],
    model_max_length: int,
) -> Tuple[str, bool]:
    limit = max_user_prompt_tokens(tokenizer, chi_prompt, model_max_length)
    return truncate_to_tokens(prompt, tokenizer, limit)


def fit_prompt_for_safety(
    prompt: str,
    safety_tokenizer,
    max_user_tokens: int = DEFAULT_SAFETY_USER_MAX_TOKENS,
) -> Tuple[str, bool]:
    return truncate_to_tokens(prompt, safety_tokenizer, max_user_tokens)


def split_prompt_chunks(
    prompt: str,
    tokenizer,
    chi_prompt: Optional[List[str]],
    model_max_length: int,
) -> List[str]:
    """Split a very long prompt into chunks that each fit the text encoder budget."""
    limit = max_user_prompt_tokens(tokenizer, chi_prompt, model_max_length)
    text = prompt.strip()
    if not text or _encode_len(tokenizer, text) <= limit:
        return [text] if text else [""]

    chunks: List[str] = []
    # Split on paragraph / sentence boundaries, then pack into token-budget chunks.
    parts = re.split(r"(?<=[.!?])\s+|\n\n+", text)
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current} {part}".strip() if current else part
        if _encode_len(tokenizer, candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            fitted, _ = truncate_to_tokens(part, tokenizer, limit)
            current = fitted
    if current:
        chunks.append(current)
    return chunks or [truncate_to_tokens(text, tokenizer, limit)[0]]
