"""Render storyboard keyframes with FLUX.2 [klein] 4B on the CPU.

Text encoder and transformer never share memory: every prompt is encoded first
and cached on disk, then the encoder is dropped before the transformer loads.
That keeps the peak below ~10 GB, so a 16 GB machine without a GPU is enough.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from storyboard import Storyboard, load_storyboard

DTYPE = torch.bfloat16
STEPS = 4  # klein is step-distilled; more steps do not add detail
MAX_TOKENS = 256


def _embedding_path(cache: Path, prompt: str) -> Path:
    return cache / f"{hashlib.sha1(prompt.encode()).hexdigest()[:16]}.pt"


def encode_prompts(model: Path, cache: Path, prompts: list[str]) -> None:
    missing = [
        p for p in dict.fromkeys(prompts) if not _embedding_path(cache, p).exists()
    ]
    if not missing:
        return
    cache.mkdir(parents=True, exist_ok=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        model, transformer=None, vae=None, torch_dtype=DTYPE
    )
    for prompt in missing:
        with torch.inference_mode():
            embeds, _ = pipe.encode_prompt(
                prompt=prompt, max_sequence_length=MAX_TOKENS
            )
        torch.save(embeds.clone(), _embedding_path(cache, prompt))
    del pipe
    gc.collect()


def render(board: Storyboard, model: Path, only: set[str], force: bool) -> None:
    jobs = [
        k
        for k in board.keyframes
        if (not only or k.id in only)
        and (force or not board.keyframe_path(k.id).exists())
    ]
    if not jobs:
        print("keyframes: nothing to do")
        return
    cache = board.work_dir / "cache" / "klein"
    encode_prompts(model, cache, [board.image_prompt(k) for k in jobs])
    pipe = Flux2KleinPipeline.from_pretrained(
        model, text_encoder=None, tokenizer=None, torch_dtype=DTYPE
    )
    pipe.set_progress_bar_config(disable=True)
    for job in jobs:
        started = time.time()
        width, height = job.size or board.size
        ref_size = (round(width * job.ref_scale), round(height * job.ref_scale))
        refs = [
            Image.open(board.keyframe_path(r))
            .convert("RGB")
            .resize(ref_size, Image.LANCZOS)
            for r in job.refs
        ]
        embeds = torch.load(_embedding_path(cache, board.image_prompt(job)))
        with torch.inference_mode():
            image = pipe(
                image=refs or None,
                prompt_embeds=embeds,
                width=width,
                height=height,
                num_inference_steps=STEPS,
                guidance_scale=1.0,
                generator=torch.Generator("cpu").manual_seed(job.seed),
            ).images[0]
        path = board.keyframe_path(job.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        print(f"keyframe {job.id}: {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storyboard", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    render(load_storyboard(args.storyboard), args.model, set(args.only), args.force)


if __name__ == "__main__":
    main()
