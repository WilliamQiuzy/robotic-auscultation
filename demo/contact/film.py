"""Compose the three synchronized simulation views and quantitative overlays."""

import json
from functools import lru_cache

import numpy as np
import OpenEXR
import skia

from .robotcam import HEIGHT, WIDTH, RobotCam, validate_depth
from .simulate import FPS, HZ, ROOT, TARGET

SCENE = (24, 88, 1248, 702)
RGB = (1288, 88, 608, 342)
DEPTH = (1288, 448, 608, 342)
PANELS = {"scene": SCENE, "rgb": RGB, "depth": DEPTH}
BG, FG, MUTED, RULE = 0xFF101619, 0xFFF5F8F6, 0xFFADBFBE, 0xFF344144
MINT, AMBER = 0xFF9DFADE, 0xFFFFAF65
# Near to far in millimetres. Darken the room beyond the camera's working volume.
STOPS = [200, 300, 400, 480, 525, 600, 700, 1000, 3000]
COLORS = [
    0xFFE69A,
    0xFFA366,
    0xF76D50,
    0x36C2C1,
    0x2776AF,
    0x374575,
    0x202E4F,
    0x142138,
    0x0A111F,
]
LUT = np.stack(
    [np.interp(np.arange(3001), STOPS, [(color >> k) & 255 for color in COLORS]) for k in [16, 8, 0]],
    axis=1,
).astype(np.uint8)


def read_frame(root, f):
    path = root / "sensor"
    metadata = json.loads((path / f"{f:04d}.json").read_text())
    with OpenEXR.File(str(path / f"depth-{f:04d}.exr")) as image:
        data = image.channels()["V"].pixels
        z, first, errors = validate_depth(data, metadata)
    return (
        z,
        {
            "uv": np.round(metadata["uv"], 3).tolist(),
            "visible": metadata["visible"],
            "first_mm": round(first * 1000, 2),
        },
        errors,
    )


def depth_rgb(z):
    colors = LUT[np.clip(np.nan_to_num(z) * 1000, 0, 3000).astype(int)]
    colors[~np.isfinite(z)] = 0
    return np.dstack((colors, np.full(z.shape, 255, dtype=np.uint8)))


@lru_cache(maxsize=12)
def typeface(weight):
    face = skia.Typeface.MakeFromFile(str(ROOT / "docs/assets/fonts/Manrope-Variable.ttf"))
    vp = skia.FontArguments.VariationPosition
    coords = vp.Coordinates([vp.Coordinate(0x77676874, weight)])
    return face.makeClone(skia.FontArguments().setVariationDesignPosition(vp(coords)))


def ink(color, width=0):
    p = skia.Paint(Color=int(color), AntiAlias=True)
    if width:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    return p


class Film:
    def __init__(self, trace):
        self.trace = trace
        self.surface = skia.Surface(1920, 1080)
        self.c = self.surface.getCanvas()

    def text(self, x, y, label, size=23, color=FG, weight=620, right=False):
        font = skia.Font(typeface(weight), size)
        font.setSubpixel(True)
        width = font.measureText(label)
        self.c.drawString(label, x - width if right else x, y, font, ink(color))
        return width

    def box(self, rect, color, rad=0):
        self.c.drawRoundRect(skia.Rect.MakeXYWH(*rect), rad, rad, ink(color))

    def line(self, x1, y1, x2, y2, color=RULE, w=2):
        self.c.drawLine(x1, y1, x2, y2, ink(color, w))

    def image(self, image, rect):
        dst = skia.Rect.MakeXYWH(*rect)
        self.c.drawImageRect(image, dst, skia.SamplingOptions(skia.FilterMode.kLinear))

    def tag(self, x, y, label, w, color=FG):
        self.box((x, y, w, 38), 0xDE121A1D, 6)
        self.text(x + 13, y + 26, label, 19, color, 690)

    def frame(self, root, f, depth, probe):
        self.c.clear(BG)
        t = f / FPS
        for rect, folder in [(SCENE, "frames"), (RGB, "sensor")]:
            self.image(skia.Image.open(str(root / folder / f"{f:04d}.png")), rect)
        self.image(
            skia.Image.fromarray(depth_rgb(depth), colorType=skia.ColorType.kRGB_888x_ColorType),
            DEPTH,
        )
        for i, h in enumerate([4, 11, 19, 12, 5]):
            self.line(33 + i * 9, 44 - h, 33 + i * 9, 44 + h, MINT, 5)
        self.text(94, 57, "Robotic Auscultation", 36, FG, 730)
        self.line(485, 30, 485, 60)
        self.text(512, 54, "OpenArm   /   MuJoCo", 24, MUTED)
        self.c.drawCircle(1476, 45, 6, ink(MINT))
        self.text(1495, 53, "SIMULATION", 21, MINT, 690)
        self.text(1770, 54, f"{t:05.2f} s", 25, FG, 640, True)
        self.text(
            1888,
            54,
            f"{f + 1:03} / {self.trace['duration'] * FPS}",
            21,
            MUTED,
            550,
            True,
        )
        self.tag(48, 112, "CAMERA ASSEMBLY" if f < 24 else "EXTERNAL", 211 if f < 24 else 130)
        if 24 <= f < 51 or f >= 195:
            uv = json.loads((root / "frames" / f"{f:04d}.json").read_text())
            x, y = SCENE[0] + uv[0] * SCENE[2], SCENE[1] + uv[1] * SCENE[3]
            self.line(x - 12, y, x - 65, y - 43, BG, 2)
            self.line(x - 65, y - 43, x - 114, y - 43, BG, 2)
            self.c.drawCircle(x, y, 9, ink(BG, 2))
            self.c.drawCircle(x, y, 5, ink(MINT))
            self.tag(x - 296, y - 62, "RGB-D CAMERA", 183, MINT)
        self.tag(1304, 104, "ROBOTCAM   /   RGB", 211)
        self.tag(1304, 464, "OPTICAL DEPTH", 178)
        for rect in [RGB, DEPTH]:
            x = rect[0] + probe["uv"][0] * rect[2] / WIDTH
            y = rect[1] + probe["uv"][1] * rect[3] / HEIGHT
            color = MINT if probe["visible"] else AMBER
            for m, n in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
                for shade, width in [(0xAC101614, 5), (color, 2)]:
                    self.line(x + m * 15, y + n * 15, x + m * 15, y + n * 9, shade, width)
                    self.line(x + m * 15, y + n * 15, x + m * 9, y + n * 15, shade, width)
        self.tag(
            1687,
            376,
            "SITE VISIBLE" if probe["visible"] else "SITE OCCLUDED",
            193,
            color,
        )
        self.box((1304, 729, 576, 43), 0xD9101619, 5)
        self.text(1316, 758, "0.2 m", 20)
        self.text(1865, 758, "0.7 m", 20, right=True)
        for i in range(416):
            r, g, b = map(int, LUT[int(200 + 500 * i / 415)])
            self.line(1382 + i, 746, 1382 + i, 755, 0xFF000000 + (r << 16) + (g << 8) + b, 1.2)
        self.telemetry(t, probe)
        return self.surface.makeImageSnapshot()

    def telemetry(self, t, probe):
        trace = self.trace
        i = int(t * trace["hz"] + 0.5 + 1e-8)
        top = 830
        phase = (
            "Approach"
            if t < trace["touch_s"]
            else "Contact"
            if t < trace["hold"][0]
            else "Hold"
            if t < trace["hold"][1]
            else "Release"
            if t < trace["release_s"]
            else "Retract"
        )
        for x, label, value, unit in [
            (38, "PHASE", phase, ""),
            (348, "CONTACT FORCE", f"{trace['force_n'][i]:.2f}", "N"),
            (635, "SPRING TRAVEL", f"{max(0, trace['travel_mm'][i]):.2f}", "mm"),
            (929, "FIRST SURFACE", str(round(probe["first_mm"])), "mm"),
        ]:
            self.text(x, top + 31, label, 20, MUTED, 660)
            w = self.text(x, top + 101, value, 54, MINT if not unit else FG, 660)
            if unit:
                self.text(x + w + 12, top + 101, unit, 30, MUTED)
        self.text(1255, top + 31, "FORCE", 20, MUTED, 660)
        self.text(1880, top + 31, "4 N target", 21, MUTED, right=True)
        self.line(1255, 898, 1880, 898, RULE, 2)
        force = np.asarray(trace["force_n"])
        for first, last, shade in [(0, i, MINT), (i, len(force) - 1, 0xFF67827E)]:
            path = skia.Path()
            for j in range(first, last + 1):
                x = 1255 + 625 * j / (len(force) - 1)
                y = 958 - 15 * force[j]
                (path.moveTo if j == first else path.lineTo)(x, y)
            self.c.drawPath(path, ink(shade, 3))
        self.c.drawCircle(1255 + 625 * i / (len(force) - 1), 958 - 15 * force[i], 7, ink(MINT))
        self.line(38, 990, 1880, 990)
        self.text(38, 1040, "SYNTHETIC AUDIO", 18, MUTED, 680)
        for j, v in enumerate(trace["audio_rms"][::4]):
            x = 260 + 6.5 * j
            h = min(25, 1 + 58 * np.sqrt(v))
            self.line(x, 1034 - h, x, 1034 + h, MINT if j * 4 <= i else 0xFF546564, 3)


def compose(run, trace, directory, state):
    sensor = RobotCam.for_study()
    camera = json.loads((run / "sensor/camera.json").read_text())
    if not (
        np.allclose(camera["K"], sensor.k)
        and np.allclose(camera["world_from_optical"], sensor.world_from_optical)
    ):
        raise ValueError("RobotCam calibration differs from the current study")
    for pattern in ("*.png", "depth-*.exr", "[0-9]*.json"):
        if len(list((run / "sensor").glob(pattern))) != trace["duration"] * FPS:
            raise ValueError(f"Incomplete RobotCam sequence for {pattern}. Render with --sensor first.")
    film = Film(trace)
    directory.mkdir(exist_ok=True)
    probes, errors = [], []
    for f in range(trace["duration"] * FPS):
        z, probe, checks = read_frame(run, f)
        row = state[round(f * HZ / FPS)]
        expected, _ = sensor.project(TARGET + [row[3], 0, 0])
        if not np.allclose(probe["uv"], expected, rtol=0, atol=0.00051):
            raise ValueError(f"RobotCam and surface motion differ at frame {f}")
        probes.append(probe)
        errors.extend(checks)
        shot = film.frame(run, f, z, probe)
        shot.save(str(directory / f"{f:04d}.png"))
    return {
        "camera": camera,
        "fps": FPS,
        "frames": probes,
        "panels": PANELS,
        "validation": {
            "samples": len(errors),
            "max_error_mm": round(max(errors) * 1000, 5),
            "median_error_mm": round(float(np.median(errors)) * 1000, 5),
        },
    }
