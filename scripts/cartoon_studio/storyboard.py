"""Storyboard format shared by every step of the cartoon studio.

A storyboard is one TOML file. Paths it produces live under
``storage/cartoon_studio/<slug>/`` (git-ignored), so the repository only ever
holds the story, never the generated media.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAYS = ("", "rain", "dust")


@dataclass(frozen=True)
class Keyframe:
    id: str
    prompt: str
    refs: tuple[str, ...] = ()
    seed: int = 1
    size: tuple[int, int] | None = None
    ref_scale: float = (
        0.5  # half size keeps a character; use 0.75+ to keep a composition
    )


@dataclass(frozen=True)
class Shot:
    id: str
    keyframe: str
    seconds: float
    motion: str = ""  # image-to-video prompt; empty = no generated clip
    clip: str = ""  # reuse the generated clip of another shot
    seed: int = 1
    reverse: bool = False
    loop: bool = False  # play a short clip back and forth for repeated actions
    start: float = 0.0  # seconds to skip at the head of the generated clip
    speed: float = 0.67  # 24 fps footage played at 16 fps reads as hand-drawn
    poses: tuple[str, ...] = ()  # keyframes to cycle through instead of a clip
    pose_fps: float = 6.0
    zoom: tuple[float, float] = (1.0, 1.0)
    focus: tuple[float, float] = (0.5, 0.5)
    shake: float = 0.0
    skip: bool = False  # enter through the fast-forward transition
    daylight: float = 0.0  # day/night cycles per second
    overlay: str = ""  # "rain" or "dust"


@dataclass(frozen=True)
class Sound:
    file: str
    at: float
    gain: float = 0.0
    start: float = 0.0
    seconds: float | None = None
    rate: float = 1.0
    fade_in: float = 0.003
    fade_out: float = 0.03
    pan: float = 0.0
    reverb: float = 0.0


@dataclass(frozen=True)
class Storyboard:
    slug: str
    hook: str
    size: tuple[int, int]
    style: str
    cast: dict[str, str]
    keyframes: tuple[Keyframe, ...]
    shots: tuple[Shot, ...]
    sounds: tuple[Sound, ...] = field(default=())

    @property
    def work_dir(self) -> Path:
        return REPO_ROOT / "storage" / "cartoon_studio" / self.slug

    def keyframe_path(self, keyframe_id: str) -> Path:
        return self.work_dir / "keyframes" / f"{keyframe_id}.png"

    def clip_path(self, shot_id: str) -> Path:
        return self.work_dir / "clips" / f"{shot_id}.mp4"

    def image_prompt(self, keyframe: Keyframe) -> str:
        return f"{keyframe.prompt.format(**self.cast)} {self.style}".strip()

    def shot_starts(self) -> dict[str, float]:
        starts, clock = {}, 0.0
        for shot in self.shots:
            starts[shot.id] = clock
            clock += shot.seconds
        return starts

    @property
    def duration(self) -> float:
        return sum(shot.seconds for shot in self.shots)


def _sound(raw: dict, starts: dict[str, float]) -> Sound:
    raw = dict(raw)
    shot = raw.pop("shot", None)
    if shot is not None:
        if shot not in starts:
            raise ValueError(
                f"sound {raw.get('file')!r} points at unknown shot {shot!r}"
            )
        raw["at"] = starts[shot] + raw.get("at", 0.0)
    return Sound(**raw)


def load_storyboard(path: Path) -> Storyboard:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    keyframes = tuple(
        Keyframe(
            **{
                **raw,
                "refs": tuple(raw.get("refs", ())),
                "size": tuple(raw["size"]) if "size" in raw else None,
            }
        )
        for raw in data.get("keyframes", [])
    )
    shots = tuple(
        Shot(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
        for raw in data.get("shots", [])
    )

    seen: set[str] = set()
    for keyframe in keyframes:
        unknown = [r for r in keyframe.refs if r not in seen]
        if unknown:
            raise ValueError(
                f"keyframe {keyframe.id!r}: refs must come earlier: {unknown}"
            )
        if keyframe.id in seen:
            raise ValueError(f"duplicate keyframe id {keyframe.id!r}")
        seen.add(keyframe.id)
    shot_ids = [shot.id for shot in shots]
    if len(set(shot_ids)) != len(shot_ids):
        raise ValueError("duplicate shot id")
    for shot in shots:
        for name in (shot.keyframe, *shot.poses):
            if name not in seen:
                raise ValueError(f"shot {shot.id!r}: unknown keyframe {name!r}")
        if shot.clip and shot.clip not in shot_ids:
            raise ValueError(f"shot {shot.id!r}: unknown clip {shot.clip!r}")
        if shot.overlay not in OVERLAYS:
            raise ValueError(f"shot {shot.id!r}: unknown overlay {shot.overlay!r}")
        if shot.seconds <= 0:
            raise ValueError(f"shot {shot.id!r}: seconds must be positive")

    board = Storyboard(
        slug=data["slug"],
        hook=data["hook"],
        size=tuple(data["size"]),
        style=data["style"].strip(),
        cast=data.get("cast", {}),
        keyframes=keyframes,
        shots=shots,
    )
    starts = board.shot_starts()
    sounds = tuple(_sound(raw, starts) for raw in data.get("sounds", []))
    return Storyboard(**{**board.__dict__, "sounds": sounds})
