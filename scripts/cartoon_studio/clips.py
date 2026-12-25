"""Animate keyframes with FastWan2.2-TI2V-5B (3-step distilled) on the CPU.

Memory plan for a 16 GB machine: encode prompts -> free the 11 GB text encoder,
VAE-encode the stills -> free the VAE, run the 10 GB transformer over all shots,
free it, then VAE-decode. Every stage caches to disk, so an interrupted run
continues where it stopped.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from PIL import Image
from transformers import AutoTokenizer, UMT5EncoderModel

from storyboard import Shot, Storyboard, load_storyboard

DTYPE = torch.bfloat16
MODEL_FPS = 24
SIGMAS = (1.0, 0.757, 0.522)  # DMD schedule the model was distilled on
MAX_TOKENS = 512
LOOP_FRAMES = 21
MOTION_STYLE = (
    "2D hand-drawn cartoon animation, ink outlines and watercolor, consistent character, "
    "static camera."
)


def frame_count(shot: Shot) -> int:
    """Smallest 4n+1 frame count that covers the shot after its trim."""
    if shot.loop:
        return LOOP_FRAMES
    needed = (shot.start + shot.seconds * shot.speed) * MODEL_FPS
    return max(17, 4 * int(np.ceil((needed - 1) / 4)) + 1)


def _digest(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


class ClipRenderer:
    def __init__(self, board: Storyboard, model: Path, size: tuple[int, int]):
        self.board, self.model, self.size = board, model, size
        self.cache = board.work_dir / "cache" / "wan"
        self.cache.mkdir(parents=True, exist_ok=True)

    def _motion(self, shot: Shot) -> str:
        return f"{shot.motion.format(**self.board.cast)} {MOTION_STYLE}"

    def _text_path(self, shot: Shot) -> Path:
        return self.cache / f"text-{_digest(self._motion(shot))}.pt"

    def _still_path(self, shot: Shot) -> Path:
        image = self.board.keyframe_path(shot.keyframe)
        return (
            self.cache / f"still-{_digest(image, image.stat().st_mtime, self.size)}.pt"
        )

    def _latent_path(self, shot: Shot) -> Path:
        key = _digest(
            self._text_path(shot).name,
            self._still_path(shot).name,
            frame_count(shot),
            shot.seed,
        )
        return self.cache / f"latent-{key}.pt"

    def encode_text(self, shots: list[Shot]) -> None:
        todo = [s for s in shots if not self._text_path(s).exists()]
        if not todo:
            return
        tokenizer = AutoTokenizer.from_pretrained(self.model / "tokenizer")
        encoder = UMT5EncoderModel.from_pretrained(
            self.model / "text_encoder", dtype=DTYPE
        )
        for shot in todo:
            tokens = tokenizer(
                self._motion(shot),
                max_length=MAX_TOKENS,
                truncation=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                hidden = encoder(**tokens).last_hidden_state
            padded = torch.zeros(1, MAX_TOKENS, hidden.shape[-1], dtype=DTYPE)
            padded[:, : hidden.shape[1]] = hidden
            torch.save(padded, self._text_path(shot))
        del encoder
        gc.collect()

    def _vae(self) -> tuple[AutoencoderKLWan, torch.Tensor, torch.Tensor]:
        vae = AutoencoderKLWan.from_pretrained(
            self.model / "vae", torch_dtype=DTYPE
        ).eval()
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        return vae, mean, std

    def encode_stills(self, shots: list[Shot]) -> None:
        todo = [s for s in shots if not self._still_path(s).exists()]
        if not todo:
            return
        vae, mean, std = self._vae()
        for shot in todo:
            image = Image.open(self.board.keyframe_path(shot.keyframe)).convert("RGB")
            image = image.resize(self.size, Image.LANCZOS)
            pixels = torch.from_numpy(np.asarray(image).copy()).float() / 127.5 - 1
            pixels = pixels.permute(2, 0, 1)[None, :, None].to(DTYPE)
            with torch.inference_mode():
                latent = vae.encode(pixels).latent_dist.mode().float()
            torch.save((latent - mean) / std, self._still_path(shot))
        del vae
        gc.collect()

    def denoise(self, shots: list[Shot]) -> None:
        todo = [s for s in shots if not self._latent_path(s).exists()]
        if not todo:
            return
        net = WanTransformer3DModel.from_pretrained(
            self.model / "transformer", torch_dtype=DTYPE
        ).eval()
        for shot in todo:
            started = time.time()
            still = torch.load(self._still_path(shot))
            text = torch.load(self._text_path(shot))
            frames = (frame_count(shot) - 1) // 4 + 1
            rng = torch.Generator("cpu").manual_seed(shot.seed)
            shape = (1, still.shape[1], frames, *still.shape[-2:])
            sample = torch.randn(shape, generator=rng)
            tokens_per_frame = (shape[-2] // 2) * (shape[-1] // 2)
            for index, sigma in enumerate(SIGMAS):
                sample[:, :, 0] = still[:, :, 0]
                steps = torch.full((1, frames * tokens_per_frame), sigma * 1000)
                steps[:, :tokens_per_frame] = 0  # the still is already clean
                with torch.inference_mode():
                    flow = net(
                        hidden_states=sample.to(DTYPE),
                        timestep=steps,
                        encoder_hidden_states=text,
                        return_dict=False,
                    )[0].float()
                sample = sample - sigma * flow
                if index + 1 < len(SIGMAS):
                    ahead = SIGMAS[index + 1]
                    sample = (1 - ahead) * sample + ahead * torch.randn(
                        shape, generator=rng
                    )
            sample[:, :, 0] = still[:, :, 0]
            torch.save(sample.clone(), self._latent_path(shot))
            print(f"denoise {shot.id}: {time.time() - started:.0f}s", flush=True)
        del net
        gc.collect()

    def decode(self, shots: list[Shot], force: bool) -> None:
        todo = []
        for shot in shots:
            clip = self.board.clip_path(shot.id)
            latent = self._latent_path(shot)
            if (
                force
                or not clip.exists()
                or clip.stat().st_mtime < latent.stat().st_mtime
            ):
                todo.append(shot)
        if not todo:
            return
        vae, mean, std = self._vae()
        for shot in todo:
            started = time.time()
            latent = (torch.load(self._latent_path(shot)) * std + mean).to(DTYPE)
            with torch.inference_mode():
                video = vae.decode(latent, return_dict=False)[0]
            pixels = ((video[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
            write_video(
                pixels.permute(1, 2, 3, 0).numpy(), self.board.clip_path(shot.id)
            )
            print(f"decode {shot.id}: {time.time() - started:.0f}s", flush=True)
        del vae
        gc.collect()


def write_video(frames: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(MODEL_FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv444p", str(path),
    ]  # fmt: skip
    subprocess.run(command, input=frames.tobytes(), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storyboard", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument(
        "--size", type=int, nargs=2, default=(640, 704), metavar=("W", "H")
    )
    parser.add_argument(
        "--force", action="store_true", help="decode again even if a clip exists"
    )
    args = parser.parse_args()

    board = load_storyboard(args.storyboard)
    shots = [
        s for s in board.shots if s.motion and (not args.only or s.id in args.only)
    ]
    renderer = ClipRenderer(board, args.model, tuple(args.size))
    renderer.encode_text(shots)
    renderer.encode_stills(shots)
    renderer.denoise(shots)
    renderer.decode(shots, args.force)


if __name__ == "__main__":
    main()
