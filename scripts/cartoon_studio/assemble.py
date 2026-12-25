"""Cut the shots together: 1080x1920, hook on top, cartoon in the middle, sound."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sound import mix
from storyboard import Shot, Storyboard, load_storyboard

FPS = 30
CANVAS = (1080, 1920)
PICTURE_TOP = 372  # leaves room for the hook above and TikTok's caption below
HOOK_CENTER = 262
FLASH = 0.22  # seconds the white flash of a skip needs to fade
GLYPH = 0.5  # seconds the fast-forward glyph stays visible
LOOP_START = 4  # frames until the colour match has settled
SMEAR = 0.13  # seconds of horizontal smear before a skip


def _read_clip(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(frames)


def _color_terms(pixels: np.ndarray) -> np.ndarray:
    b, g, r = np.moveaxis(pixels, -1, 0)
    return np.stack(
        [b, g, r, b * g, b * r, g * r, b * b, g * g, r * r, np.ones_like(b)], axis=-1
    )


def _match_colors(
    frames: np.ndarray, still: np.ndarray, settled: int = 7
) -> np.ndarray:
    """Undo the contrast and saturation drift of the distilled video model.

    The drift is complete after a few frames, while the picture still lines up
    with its keyframe. A quadratic colour transform fitted on those pixels gives
    one steady grade for the whole clip; moving parts are dropped as outliers.
    """
    height, width = frames.shape[1:3]
    still = cv2.resize(still, (width, height), interpolation=cv2.INTER_AREA)
    settled = min(settled, len(frames) - 1)

    def flat(image: np.ndarray) -> np.ndarray:
        small = cv2.resize(cv2.GaussianBlur(image, (0, 0), 3), None, fx=0.25, fy=0.25)
        return small.reshape(-1, 3).astype(np.float32) / 255

    have, want = _color_terms(flat(frames[settled])), flat(still)
    keep = np.ones(len(want), bool)
    for _ in range(4):
        # A little ridge towards zero curvature keeps rare colours well-behaved.
        ridge = (
            np.diag([0, 0, 0, 1, 1, 1, 1, 1, 1, 0]).astype(np.float32)
            * 0.002
            * keep.sum()
        )
        normal = have[keep].T @ have[keep] + ridge
        transform = np.linalg.solve(normal, have[keep].T @ want[keep])
        error = np.abs(have @ transform - want).max(axis=1)
        keep = error <= np.quantile(error, 0.75)
    graded = []
    for index, frame in enumerate(frames):
        fixed = _color_terms(frame.astype(np.float32) / 255) @ transform
        fixed = (np.clip(fixed, 0, 1) * 255).astype(np.uint8)
        ramp = min(index / 4, 1.0)  # the first frames are still the keyframe itself
        graded.append(cv2.addWeighted(frame, 1 - ramp, fixed, ramp, 0))
    return np.stack(graded)


class Boil:
    """Tiny line wobble that changes a few times a second, like redrawn cels."""

    def __init__(self, width: int, height: int, amount: float = 1.5, variants: int = 6):
        rng = np.random.default_rng(7)
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        self.maps = []
        for _ in range(variants):
            grid = rng.normal(0, 1, (2, height // 60, width // 60)).astype(np.float32)
            dx, dy = (
                cv2.resize(g, (width, height), interpolation=cv2.INTER_CUBIC)
                for g in grid
            )
            self.maps.append((xs + dx * amount, ys + dy * amount))

    def __call__(self, image: np.ndarray, clock: float) -> np.ndarray:
        mx, my = self.maps[int(clock * 7) % len(self.maps)]
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _paper(width: int, height: int) -> np.ndarray:
    """Multiplicative paper grain; ties generated clips and stills together."""
    rng = np.random.default_rng(5)
    fine = cv2.GaussianBlur(
        rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 0.8
    )
    coarse = cv2.GaussianBlur(
        rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 5
    )
    grain = 0.026 * fine / fine.std() + 0.014 * coarse / coarse.std()
    return (1.0 + grain)[..., None].astype(np.float32)


class ShotSource:
    """Delivers the raw picture of one shot at a given time."""

    def __init__(self, board: Storyboard, shot: Shot, width: int, height: int):
        self.shot, self.size = shot, (width, height)
        clip = board.clip_path(shot.clip or shot.id)
        self.frames, self.is_clip = None, False
        if shot.poses:
            self.frames = [self._load(board.keyframe_path(p)) for p in shot.poses]
        elif (shot.motion or shot.clip) and clip.exists():
            still = cv2.imread(str(board.keyframe_path(shot.keyframe)))
            self.frames, self.is_clip = _match_colors(_read_clip(clip), still), True
        else:
            self.frames = [self._load(board.keyframe_path(shot.keyframe))]

    def _load(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        return cv2.resize(image, self.size, interpolation=cv2.INTER_LANCZOS4)

    def at(self, clock: float) -> np.ndarray:
        if not self.is_clip:
            return self.frames[int(clock * self.shot.pose_fps) % len(self.frames)]
        index = int((self.shot.start + clock * self.shot.speed) * 24)
        if self.shot.loop:
            # Bounce between the end and the first graded frame, not the still.
            span = len(self.frames) - 1 - LOOP_START
            index = LOOP_START + span - abs(index % (2 * span) - span)
        index = min(index, len(self.frames) - 1)
        if self.shot.reverse:
            used = min(
                int(self.shot.seconds * self.shot.speed * 24), len(self.frames) - 1
            )
            index = max(used - index, 0)
        frame = cv2.resize(
            self.frames[index], self.size, interpolation=cv2.INTER_LANCZOS4
        )
        soft = cv2.GaussianBlur(frame, (0, 0), 2.0)
        return cv2.addWeighted(frame, 1.55, soft, -0.55, 0)


def _camera(
    image: np.ndarray, shot: Shot, clock: float, rng: np.random.Generator
) -> np.ndarray:
    height, width = image.shape[:2]
    progress = min(clock / shot.seconds, 1.0)
    scale = shot.zoom[0] + (shot.zoom[1] - shot.zoom[0]) * progress
    jitter = rng.normal(0, 7, 2) * shot.shake
    scale = max(scale, 1.0 + 0.03 * bool(shot.shake))
    if scale == 1.0:
        return image
    fx, fy = shot.focus[0] * width, shot.focus[1] * height
    matrix = np.float32(
        [
            [scale, 0, fx * (1 - scale) + jitter[0]],
            [0, scale, fy * (1 - scale) + jitter[1]],
        ]
    )
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )


def _daylight(image: np.ndarray, shot: Shot, clock: float) -> np.ndarray:
    if not shot.daylight:
        return image
    night = 0.5 - 0.5 * np.cos(2 * np.pi * shot.daylight * clock)
    tint = np.float32([1.0, 0.72, 0.6]) * 0.62  # BGR: dim and blue
    gain = 1.0 + (tint - 1.0) * night
    return np.clip(image * gain, 0, 255).astype(np.uint8)


class Weather:
    def __init__(self, width: int, height: int):
        rng = np.random.default_rng(3)
        self.width, self.height = width, height
        self.drops = rng.random((170, 4))
        self.motes = rng.random((70, 4))

    def rain(self, image: np.ndarray, clock: float) -> np.ndarray:
        layer = np.zeros(image.shape[:2], np.uint8)
        for x, y, depth, _ in self.drops:
            speed = 1.6 + depth * 1.4
            py = ((y + clock * speed) % 1.15 - 0.1) * self.height
            px = ((x - clock * 0.12 * speed) % 1.1) * self.width
            length = 26 + 46 * depth
            cv2.line(
                layer, (int(px), int(py)), (int(px - length * 0.13), int(py + length)),
                int(90 + 90 * depth), 1 + int(depth > 0.6), cv2.LINE_AA,
            )  # fmt: skip
        alpha = layer[..., None].astype(np.float32) / 255 * 0.75
        return (image * (1 - alpha) + np.float32([225, 220, 210]) * alpha).astype(
            np.uint8
        )

    def dust(self, image: np.ndarray, clock: float) -> np.ndarray:
        layer = np.zeros(image.shape[:2], np.uint8)
        for x, y, depth, phase in self.motes:
            px = (x + 0.015 * np.sin(clock * 0.9 + phase * 6.3)) * self.width
            py = ((y + clock * (0.01 + 0.02 * depth)) % 1.0) * self.height
            cv2.circle(
                layer, (int(px), int(py)), 1 + int(depth * 3), int(70 + 90 * depth), -1
            )
        layer = cv2.GaussianBlur(layer, (0, 0), 1.6)
        alpha = layer[..., None].astype(np.float32) / 255 * 0.8
        return (image * (1 - alpha) + np.float32([215, 232, 235]) * alpha).astype(
            np.uint8
        )


def _smear(image: np.ndarray, strength: float) -> np.ndarray:
    size = max(3, int(260 * strength)) | 1
    return cv2.blur(image, (size, 1))


def _skip_in(image: np.ndarray, clock: float) -> np.ndarray:
    """White flash plus the fast-forward glyph, so a skip reads without words."""
    height, width = image.shape[:2]
    out = image.astype(np.float32)
    if clock < FLASH:
        alpha = (1 - clock / FLASH) ** 1.5
        out = (
            _smear(image, 1 - clock / FLASH).astype(np.float32) * (1 - alpha)
            + 255 * alpha
        )
    if clock < GLYPH:
        alpha = 0.85 * (1 - clock / GLYPH)
        layer = np.zeros((height, width), np.uint8)
        size = int(width * 0.115 * (1 + 0.25 * clock / GLYPH))
        for side in (-1, 0):
            left = width // 2 + side * size
            triangle = np.int32(
                [[left, height // 2 - size], [left + size, height // 2],
                 [left, height // 2 + size]]
            )  # fmt: skip
            cv2.fillPoly(layer, [triangle], 255, cv2.LINE_AA)
        mask = layer[..., None].astype(np.float32) / 255 * alpha
        out = out * (1 - mask) + 255 * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def _bold_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    """Load the hook font; variable fonts open in their lightest cut otherwise."""
    font = ImageFont.truetype(str(path), size)
    try:
        axes = font.get_variation_axes()
    except OSError:  # a static font has no axes and already is what it is
        return font
    names = [
        axis["name"].decode() if isinstance(axis["name"], bytes) else axis["name"]
        for axis in axes
    ]
    font.set_variation_by_axes(
        [
            min(700, axis["maximum"]) if name == "Weight" else axis["default"]
            for name, axis in zip(names, axes)
        ]
    )
    return font


def _balanced_lines(text: str, width_of, limit: float) -> list[str]:
    """One line if it fits, else the two-line break with the shortest long line."""
    if width_of(text) <= limit:
        return [text]
    words = text.split()
    breaks = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    return list(min(breaks, key=lambda pair: max(map(width_of, pair))))


def draw_hook(text: str, font_path: Path) -> np.ndarray:
    """Black text on white line boxes, the look of TikTok's own caption tool."""
    canvas = Image.new("RGB", CANVAS, "black")
    draw = ImageDraw.Draw(canvas)
    font = _bold_font(font_path, 66)
    lines = _balanced_lines(text, lambda line: draw.textlength(line, font=font), 820)
    line_height, pad = 92, 30
    top = HOOK_CENTER - line_height * len(lines) // 2
    for index, line in enumerate(lines):
        half = draw.textlength(line, font=font) / 2 + pad
        y = top + index * line_height
        draw.rounded_rectangle(
            (CANVAS[0] / 2 - half, y - 4, CANVAS[0] / 2 + half, y + line_height + 4),
            radius=22, fill="white",
        )  # fmt: skip
    for index, line in enumerate(lines):
        y = top + index * line_height + line_height / 2
        draw.text((CANVAS[0] / 2, y), line, font=font, fill="black", anchor="mm")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def render_picture(board: Storyboard, font: Path, target: Path) -> None:
    width = CANVAS[0]
    height = round(width * board.size[1] / board.size[0] / 2) * 2
    canvas = draw_hook(board.hook, font)
    boil, weather, paper = (
        Boil(width, height),
        Weather(width, height),
        _paper(width, height),
    )
    rng = np.random.default_rng(1)
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(target),
    ]  # fmt: skip
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    starts = board.shot_starts()
    for position, shot in enumerate(board.shots):
        source = ShotSource(board, shot, width, height)
        following = (
            board.shots[position + 1] if position + 1 < len(board.shots) else None
        )
        first, last = (
            round(starts[shot.id] * FPS),
            round((starts[shot.id] + shot.seconds) * FPS),
        )
        for number in range(first, last):
            clock = (number - first) / FPS
            image = source.at(clock)
            if source.is_clip:
                image = np.clip(image * paper, 0, 255).astype(np.uint8)
            else:
                image = boil(image, clock)
            image = _daylight(image, shot, clock)
            if shot.overlay:
                image = getattr(weather, shot.overlay)(image, clock)
            image = _camera(image, shot, clock, rng)
            if shot.skip:
                image = _skip_in(image, clock)
            left = (last - number) / FPS
            if following is not None and following.skip and left < SMEAR:
                image = _smear(image, 1 - left / SMEAR)
            canvas[PICTURE_TOP : PICTURE_TOP + height] = image
            encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg could not encode the picture")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storyboard", type=Path)
    parser.add_argument(
        "--font", type=Path, required=True, help="bold TTF for the hook text"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    board = load_storyboard(args.storyboard)
    output = args.output or board.work_dir / f"{board.slug}.mp4"
    silent, audio = board.work_dir / "picture.mp4", board.work_dir / "sound.wav"
    render_picture(board, args.font, silent)
    mix(board, audio)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(audio),
         "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,alimiter=limit=0.63:level=false", "-ar", "48000", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(output)],
        check=True,
    )  # fmt: skip
    print(f"{output} ({board.duration:.1f}s)")


if __name__ == "__main__":
    main()
