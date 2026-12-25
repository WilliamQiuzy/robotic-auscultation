"""Generate synthetic Foley and a synchronized browser trace from two physics runs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .simulate import DURATION, FPS, GOAL_N, HOLD, HZ, ROOT

RATE = 48000
DISPLAY_HZ = 100


def synthesize(state):
    """Sound design only. No recordings, diagnostic signal or learned acoustics."""
    rng = np.random.default_rng(53)
    t = np.arange(len(state) * RATE // HZ) / RATE

    def interpolate(values):
        return np.interp(t, state[:, 0], values)

    def band(lo, hi):
        filt = butter(3, [lo, hi], fs=RATE, btype="band", output="sos")
        x = sosfilt(filt, rng.normal(size=len(t)))
        return x / np.std(x)

    speed = interpolate(np.linalg.norm(np.gradient(state[:, 7:], 1 / HZ, axis=0), axis=1))
    drive = np.clip(speed / 0.8, 0, 1)
    phase = np.cumsum(2 * np.pi * (98 + 136 * drive) / RATE)
    motor = (
        0.021 * np.sin(phase)
        + 0.011 * np.sin(phase * 3)
        + 0.012 * band(420, 1450)
        + 0.005 * band(2000, 4200)
    ) * drive**0.7
    load = np.clip(interpolate(state[:, 1]) / GOAL_N, 0.0, 1.0)
    # Two distinct bands follow opposite half-cycles of the prescribed breathing motion.
    flow = interpolate(np.gradient(state[:, 3], 1 / HZ))
    flow /= max(np.max(np.abs(flow)), 1e-8)
    air = load * (
        0.068 * np.maximum(0, -flow) * band(160, 610)
        + 0.05 * np.maximum(0, flow) * band(100, 360)
        + 0.009 * abs(flow) * band(710, 1200)
    )
    thud = np.zeros_like(t)
    pressed = np.flatnonzero(state[:, 1] > 0.05)
    if not pressed.size:
        raise ValueError("The simulation did not make contact")
    for i, level in [(pressed[0], 0.11), (pressed[-1], 0.055)]:
        age = np.maximum(0, t - state[i, 0])
        thud += level * np.sin(2 * np.pi * 82 * age) * np.exp(-age * 30)
    fade = np.clip(np.minimum(t, len(t) / RATE - t) / 0.08, 0, 1)
    channels = [air + thud + gain * motor + 0.0023 * band(92, 1800) for gain in (0.85, 1.0)]
    mix = np.column_stack(channels) * fade[:, None]
    return mix * (0.78 / np.max(abs(mix)))


def telemetry(state, baseline, audio):
    stride = HZ // DISPLAY_HZ
    begin, end = (int(t * HZ) for t in HOLD)
    means = [np.abs(run[begin:end, 1] - GOAL_N).mean() for run in (state, baseline)]
    wave = audio.reshape(-1, RATE // DISPLAY_HZ, 2)
    rms = np.sqrt(np.mean(wave**2, axis=(1, 2)))
    contact = np.flatnonzero(state[:, 1] > 0.05)
    return {
        "hz": DISPLAY_HZ,
        "duration": DURATION,
        "hold": HOLD,
        "goal_n": GOAL_N,
        "touch_s": state[contact[0], 0],
        "release_s": state[contact[-1], 0],
        "mae_n": np.round(means, 4).tolist(),
        "force_n": state[::stride, 1].round(3).tolist(),
        "travel_mm": (1000 * state[::stride, 2]).round(3).tolist(),
        "open_loop_n": baseline[::stride, 1].round(3).tolist(),
        "audio_rms": rms.round(4).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/contact")
    parser.add_argument("--audio-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    first, second = [json.loads((p / "run.json").read_text()) for p in (args.run, args.baseline)]
    if (
        not first.pop("feedback")
        or second.pop("feedback")
        or first != second
        or (args.run / "arm.xml").read_bytes() != (args.baseline / "arm.xml").read_bytes()
    ):
        raise ValueError("Expected feedback, then open loop on the same model and motion")
    if first["surface"] != "clothed":
        raise ValueError("The public player requires the seated, clothed surface")
    state, baseline = [np.load(path / "state.npy") for path in (args.run, args.baseline)]
    if state.shape != (HZ * DURATION, 14) or not np.array_equal(state[:, [0, 3]], baseline[:, [0, 3]]):
        raise ValueError("Expected two time-aligned runs with the same surface motion")
    if not args.audio_only:
        frames = args.run / "frames"
        if sorted(frames.glob("*.png")) != [frames / f"{i:04d}.png" for i in range(FPS * DURATION)]:
            raise ValueError("Expected one complete frame sequence")
    audio = synthesize(state)
    wavfile.write(args.run / "mix.wav", RATE, (audio * 32767).round().astype(np.int16))
    trace = telemetry(state, baseline, audio)
    (out / "trace.json").write_text(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")
    if args.audio_only:
        return

    def ffmpeg(*options):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *options], check=True)

    from .film import compose

    frames = args.run / "composition"
    camera = compose(args.run, trace, frames, state)
    ffmpeg(
        "-framerate",
        str(FPS),
        "-i",
        frames / "%04d.png",
        "-i",
        args.run / "mix.wav",
        "-t",
        str(DURATION),
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        out / "cycle.mp4",
    )
    ffmpeg("-i", frames / "0030.png", "-q:v", "2", out / "cover.jpg")
    with TemporaryDirectory() as folder:
        ffmpeg(
            "-framerate",
            str(FPS),
            "-i",
            frames / "%04d.png",
            "-vf",
            "fps=8,scale=1056:-2:flags=lanczos",
            "-t",
            str(DURATION),
            Path(folder) / "%03d.png",
        )
        subprocess.run(
            [
                "img2webp",
                "-loop",
                "0",
                "-lossy",
                "-q",
                "82",
                "-d",
                "125",
                *sorted(Path(folder).glob("*.png")),
                "-o",
                out / "loop.webp",
            ],
            check=True,
        )

    camera["sha256"] = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("trace.json", "cycle.mp4", "cover.jpg", "loop.webp")
    }
    (out / "robotcam.json").write_text(json.dumps(camera, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
