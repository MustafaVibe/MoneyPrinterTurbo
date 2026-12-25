"""Sound track: CC0 field recordings plus a few synthesised effects, no voice.

``fsd/<id>`` is a clip from FSD50K (Freesound), downloaded once and refused
unless its licence is CC0. ``synth/<name>?key=value`` is generated here.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import soundfile
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from storyboard import REPO_ROOT, Sound, Storyboard

RATE = 48_000
LIBRARY = REPO_ROOT / "storage" / "cartoon_studio" / "sfx"
FSD50K = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main"
CC0 = "creativecommons.org/publicdomain/zero"
A4 = 440.0


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * RATE)) / RATE


def _noise(seconds: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, int(seconds * RATE))


def _band(signal: np.ndarray, low: float, high: float) -> np.ndarray:
    return sosfilt(butter(2, (low, high), "band", fs=RATE, output="sos"), signal)


def _phase(frequency: np.ndarray) -> np.ndarray:
    return 2 * np.pi * np.cumsum(frequency) / RATE


def press(seconds: float = 0.45) -> np.ndarray:
    t = _time(seconds)
    thump = np.sin(_phase(55 + 120 * np.exp(-t * 38))) * np.exp(-t * 15)
    out = 0.9 * thump
    for at, level, seed in ((0.0, 0.7, 1), (0.13, 0.45, 2)):
        rel = np.clip(t - at, 0, None)
        gate = (t >= at) * np.exp(-rel * 170)
        out += level * gate * _band(_noise(seconds, seed), 1500, 9000)
        for partial, decay in ((1730, 42), (2890, 60), (4310, 85)):
            out += (
                0.16
                * level
                * (t >= at)
                * np.sin(2 * np.pi * partial * rel)
                * np.exp(-rel * decay)
            )
    spring = np.sin(_phase(330 + 45 * np.sin(2 * np.pi * 34 * t))) * np.exp(-t * 17)
    return out + 0.10 * spring * (t > 0.13)


def skip(seconds: float = 0.6) -> np.ndarray:
    """Tape fast-forward: rushing air under a rising chatter."""
    t = _time(seconds)
    x = t / seconds
    swell = np.exp(-(((x - 0.45) / 0.2) ** 2))
    air = sum(
        _band(_noise(seconds, s), low, low * 2.2) * np.exp(-(((x - at) / 0.16) ** 2))
        for s, low, at in ((3, 500, 0.25), (4, 1400, 0.42), (5, 3600, 0.58))
    )
    chatter = np.sin(_phase(650 + 2300 * x**1.3)) * (
        0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 31 * t))
    )
    return 0.8 * air + 0.16 * chatter * swell


def drone(seconds: float, base: float = 55.0) -> np.ndarray:
    t = _time(seconds)
    out = sum(
        level
        * np.sin(2 * np.pi * base * ratio * t + phase)
        * (1 + 0.3 * np.sin(2 * np.pi * lfo * t))
        for ratio, level, phase, lfo in (
            (1, 1.0, 0.0, 0.11),
            (1.007, 0.8, 1.0, 0.07),
            (1.5, 0.35, 2.0, 0.13),
            (2.996, 0.12, 0.4, 0.21),
        )  # fmt: skip
    )
    return out + 0.5 * _band(_noise(seconds, 8), 60, 260)


def tinnitus(seconds: float) -> np.ndarray:
    t = _time(seconds)
    return np.sin(2 * np.pi * 2950 * t) * np.exp(-t * 1.3) * np.minimum(t * 60, 1)


def heartbeat(seconds: float, bpm: float = 62.0) -> np.ndarray:
    t = _time(seconds)
    beat = t % (60 / bpm)
    out = np.zeros_like(t)
    for at, level in ((0.0, 1.0), (0.27, 0.65)):
        rel = np.clip(beat - at, 0, None)
        out += (
            level
            * (beat >= at)
            * np.sin(2 * np.pi * (48 * rel + 1.1 * (1 - np.exp(-rel * 30))))
            * np.exp(-rel * 16)
        )
    return out


def monitor(seconds: float, bpm: float = 58.0) -> np.ndarray:
    t = _time(seconds)
    beat = t % (60 / bpm)
    return np.sin(2 * np.pi * 960 * t) * (beat < 0.11) * np.minimum(beat * 300, 1)


def flatline(seconds: float) -> np.ndarray:
    t = _time(seconds)
    return np.sin(2 * np.pi * 960 * t) * np.minimum(t * 200, 1)


def drill(seconds: float) -> np.ndarray:
    t = _time(seconds)
    pitch = (
        2700
        + 500 * np.minimum(t * 3, 1)
        + 160 * np.sin(2 * np.pi * 1.7 * t)
        + 40 * np.sin(2 * np.pi * 23 * t)
    )
    whine = sum(np.sin(k * _phase(pitch)) / k**1.4 for k in (1, 2, 3))
    return (whine + 0.35 * _band(_noise(seconds, 6), 2500, 9000)) * np.minimum(t * 9, 1)


def sparkle(seconds: float = 0.9) -> np.ndarray:
    t = _time(seconds)
    out = np.zeros_like(t)
    for step, note in enumerate((1568, 2093, 2637, 3136)):
        rel = np.clip(t - 0.055 * step, 0, None)
        out += (
            (t >= 0.055 * step)
            * (
                np.sin(2 * np.pi * note * rel)
                + 0.3 * np.sin(2 * np.pi * note * 2.76 * rel)
            )
            * np.exp(-rel * 8)
        )
    return out


def boom(seconds: float = 2.0) -> np.ndarray:
    t = _time(seconds)
    return np.sin(_phase(34 + 60 * np.exp(-t * 9))) * np.exp(-t * 2.4) + 0.25 * _band(
        _noise(seconds, 9), 40, 200
    ) * np.exp(-t * 4)


def riser(seconds: float) -> np.ndarray:
    t = _time(seconds)
    x = t / seconds
    tone = sum(np.sin(_phase(f * 2 ** (1.0 * x))) for f in (110, 116.5, 164.8, 220))
    tremolo = 0.6 + 0.4 * np.sin(_phase(5 + 13 * x))
    return (
        0.3 * tone * tremolo + 0.8 * _band(_noise(seconds, 10), 700, 3500) * x**2
    ) * x**1.5


def _semitone(offset: int) -> float:
    return A4 * 2 ** (offset / 12)


# Minor waltz, one bar per row: bass, chord, melody as (beat, semitones from A4).
_WALTZ = (
    (-24, (-12, -9, -5), ((0, 7), (2, 3))),
    (-29, (-12, -9, -5), ((0, 0), (1, 2), (2, 3))),
    (-19, (-7, -4, 0), ((0, 5), (2, 8))),
    (-24, (-12, -9, -5), ((0, 7),)),
    (-17, (-13, -10, -5), ((0, -1), (2, 2))),
    (-22, (-13, -10, -5), ((0, 5), (1, 3), (2, 2))),
    (-24, (-12, -9, -5), ((0, 0), (2, 3))),
    (-17, (-13, -10, -5), ((0, -1),)),
)


def waltz(
    seconds: float, bpm: float = 150.0, bpm_end: float = 0.0, box: float = 0.0
) -> np.ndarray:
    """Plucked waltz; ``bpm_end`` lets it speed up, ``box=1`` plays the melody alone."""
    out = np.zeros(int((seconds + 3) * RATE))

    def pluck(
        at: float, offset: int, level: float, decay: float, bright: float
    ) -> None:
        t = _time(min(6 / decay, 3.0))
        f = _semitone(offset)
        tone = np.sin(2 * np.pi * f * t) + bright * np.sin(
            2 * np.pi * 2.0 * f * t
        ) * np.exp(-t * decay)
        tone += (
            bright
            * 0.5
            * np.sin(2 * np.pi * 5.4 * f * t)
            * np.exp(-t * decay * 4)
            * (f < 2500)
        )
        start = int(at * RATE)
        piece = (tone * np.exp(-t * decay) * np.minimum(t * 900, 1) * level)[
            : len(out) - start
        ]
        out[start : start + len(piece)] += piece

    clock, bar = 0.0, 0
    while clock < seconds:
        now = bpm + ((bpm_end or bpm) - bpm) * clock / seconds
        beat = 60 / now
        bass, chord, melody = _WALTZ[bar % len(_WALTZ)]
        if not box:
            pluck(clock, bass, 0.9, 5, 0.5)
            for index in (1, 2):
                for note in chord:
                    pluck(clock + index * beat, note, 0.22, 11, 0.4)
        for at, note in melody:
            pluck(clock + at * beat, note + 12 * int(bool(box)), 0.5, 3.2, 0.35)
        clock += 3 * beat
        bar += 1
    return out[: int(seconds * RATE)]


SYNTHS = {
    f.__name__: f
    for f in (press, skip, drone, tinnitus, heartbeat, monitor, flatline, drill, sparkle, boom, riser, waltz)
}  # fmt: skip


def _licences() -> dict[str, dict]:
    index = LIBRARY / "dev_clips_info_FSD50K.json"
    if not index.exists():
        LIBRARY.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{FSD50K}/metadata/{index.name}", index)
    return json.loads(index.read_text(encoding="utf-8"))


def fetch(clip_id: str) -> Path:
    path = LIBRARY / f"{clip_id}.wav"
    if not path.exists():
        licence = _licences()[clip_id]["license"]
        if CC0 not in licence:
            raise ValueError(
                f"FSD50K clip {clip_id} is not CC0 ({licence}); pick another one"
            )
        urllib.request.urlretrieve(f"{FSD50K}/clips/dev/{clip_id}.wav", path)
    return path


def _load(sound: Sound) -> np.ndarray:
    kind, _, name = sound.file.partition("/")
    if kind == "synth":
        name, _, query = name.partition("?")
        options = {key: float(value) for key, value in parse_qsl(query)}
        if sound.seconds is not None:
            options["seconds"] = sound.seconds / sound.rate
        return SYNTHS[name](**options)
    if kind != "fsd":
        raise ValueError(f"unknown sound source {sound.file!r}")
    data, rate = soundfile.read(fetch(name), always_2d=True)
    mono = data.mean(axis=1)
    mono = resample_poly(mono, RATE, rate) if rate != RATE else mono
    loud = np.flatnonzero(np.abs(mono) > 0.05 * np.abs(mono).max())
    return mono[max(0, loud[0] - 200) :] if len(loud) else mono


def _prepare(sound: Sound) -> np.ndarray:
    signal = _load(sound)[int(sound.start * RATE) :]
    if sound.rate != 1.0:
        positions = np.arange(0, len(signal) - 1, sound.rate)
        signal = np.interp(positions, np.arange(len(signal)), signal)
    if sound.seconds is not None:
        signal = signal[: int(sound.seconds * RATE)]
    # Level by the loud part so gains in the storyboard mean the same for every source.
    blocks = signal[: len(signal) // 2400 * 2400].reshape(-1, 2400)
    level = (
        np.sqrt((blocks**2).mean(axis=1)).max() if len(blocks) else np.abs(signal).max()
    )
    signal = signal / max(level, 1e-6) * 0.2 * 10 ** (sound.gain / 20)
    for length, edge in (
        (sound.fade_in, slice(None)),
        (sound.fade_out, slice(None, None, -1)),
    ):
        count = min(int(length * RATE), len(signal))
        signal[edge][:count] *= np.linspace(0, 1, count)
    return signal


def mix(board: Storyboard, target: Path) -> None:
    total = int(board.duration * RATE)
    dry, wet = np.zeros((total, 2)), np.zeros((total, 2))
    for sound in board.sounds:
        signal = _prepare(sound)
        start = int(sound.at * RATE)
        signal = signal[: max(0, total - start)]
        angle = (sound.pan + 1) * np.pi / 4
        stereo = signal[:, None] * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)
        dry[start : start + len(signal)] += stereo
        wet[start : start + len(signal)] += stereo * sound.reverb
    tail = _time(1.6)
    room = np.stack(
        [_noise(1.6, 20 + side) * np.exp(-tail * 4.2) for side in (0, 1)], axis=1
    )
    room /= np.sqrt((room**2).sum(axis=0))
    for side in (0, 1):
        dry[:, side] += fftconvolve(wet[:, side], room[:, side])[:total]
    soundfile.write(target, np.tanh(dry * 0.9), RATE, subtype="PCM_16")
