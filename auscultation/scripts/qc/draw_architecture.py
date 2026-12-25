"""Build the public architecture SVG and its PNG companion. Requires resvg-py."""

from html import escape
from pathlib import Path

import resvg_py

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/assets"
INK, PAPER, LINE = "#182825", "#f3f6f3", "#cdd8d4"
TEAL, ORANGE = "#006f62", "#d34a20"
FONT = "Manrope, Arial, sans-serif"

# These are independent execution paths. A browser action cannot dispatch a motor command.
LANES = [
    (
        "01",
        "Native supervision",
        "ISAAC SIM",
        TEAL,
        [
            ("camera", "Observation", "RGB-D, joints and Hall", "Prescribed target pose"),
            ("decision", "GPT-6.3 Astra", "Select a permitted skill", "or abort at a checkpoint"),
            ("shield", "Local controller", "Check the request", "Run the analytic skill"),
            ("arm", "OpenArm", "Approach, touch,", "release and return"),
        ],
        "New observation at the next checkpoint",
    ),
    (
        "02",
        "Contact dynamics",
        "MUJOCO",
        ORANGE,
        [
            ("track", "Motion reference", "Inverse kinematics", "Seven joint targets"),
            ("arm", "Arm dynamics", "Joint drives and limits", "Spring-loaded probe"),
            ("spring", "Contact solver", "Clothed back surface", "Force and spring travel"),
            ("wave", "RGB-D replay", "External, color, depth", "Force and synthetic audio"),
        ],
        "Spring travel adjusts the approach depth",
    ),
]
ICONS = {
    "camera": '<rect x="2" y="8" width="39" height="25" rx="5"/><circle cx="13" cy="20.5" r="6"/><circle cx="31" cy="20.5" r="4"/><path d="M15 39h13m-6-6v6"/>',
    "decision": '<path d="M3 22h9m14 0h6l4-12m-4 12 4 12M12 22l7-9 7 9-7 9z"/><circle cx="37" cy="7" r="3"/><circle cx="37" cy="37" r="3"/>',
    "shield": '<path d="m22 2 16 6v13q-1 13-16 20Q7 34 6 21V8zM14 21l6 6 11-12"/>',
    "arm": '<path d="M3 40h20M7 39l2-6h9l2 6m-9-15-4-9m11 10-5-12m1-8 15 6m-17 1 16 6m8-1 3 7m-6 1 8-3"/><circle cx="14" cy="28.5" r="5"/><circle cx="9" cy="9" r="5"/><circle cx="32" cy="15" r="4"/>',
    "track": '<path d="M6 30V17q0-9 9-9h14m-6-6 7 6-7 6M12 36h11q13 0 13-14"/><circle cx="6" cy="36" r="4"/><circle cx="36" cy="18" r="3"/>',
    "spring": '<path d="M2 10v24m5-12h4l3-10 5 20 5-20 5 20 3-10h5m0-12v24m4-27v30"/>',
    "wave": '<path d="M1 22h6l4-11 5 23 5-31 5 37 5-25 4 12 3-5h5"/>',
}


def text(x, y, label, size=20, weight=500, color=INK, anchor="start", spacing=0):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}" letter-spacing="{spacing}">{escape(label)}</text>'
    )


def build():
    out = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1360 776" width="1360" height="776" '
            f'font-family="{FONT}" role="img" aria-labelledby="title desc">'
        ),
        '<title id="title">Robotic auscultation architecture</title>',
        '<desc id="desc">Independent native supervision and contact simulation loops. Recorded agent decisions control playback only.</desc>',
        '<rect width="1360" height="776" fill="white"/>',
    ]
    for k, (num, title, engine, accent, stages, feedback) in enumerate(LANES):
        out.append(f'<g transform="translate(40,{35 + k * 317})">')
        out.append(text(0, 26, num, 22, 700, accent))
        out.append(text(54, 26, title, 30, 740, INK, spacing=-0.8))
        out.append(text(1280, 24, engine, 17, 700, accent, "end", 2.2))
        for i, (icon, name, detail, second) in enumerate(stages):
            x = i * 333
            key = (i == 1 and k == 0) or (i == 2 and k == 1)
            out.append(f'<g transform="translate({x},51)">')
            out.append(f'<rect width="281" height="171" rx="13" fill="{INK if key else PAPER}"/>')
            stroke = ("#8adecc" if k == 0 else "#ff976d") if key else accent
            out.append(
                f'<g transform="translate(21,16) scale(.87)" fill="none" stroke="{stroke}" '
                f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</g>'
            )
            out.append(text(22, 85, name, 24, 730, "white" if key else INK, spacing=-0.68))
            for n, info in enumerate([detail, second]):
                out.append(text(22, 118 + 27 * n, info, 19, 480, "#e0ebe7" if key else "#445954"))
            if i < 3:
                out.append(
                    f'<path d="M288 85h36m-9-7 9 7-9 7" stroke="{accent}" fill="none" stroke-width="2.5"/>'
                )
            out.append("</g>")
        x = 1139 if k == 0 else 806
        mid = (x + 140) / 2
        out.append(
            f'<path d="M{x} 222V250q0 12-12 12H152q-12 0-12-12v-21m-7 9 7-9 7 9" '
            f'fill="none" stroke="{accent}" stroke-width="2.3"/>'
        )
        out.append(f'<rect x="{mid - 197}" y="242" width="394" height="37" fill="white"/>')
        out.append(text(mid, 268, feedback, 18, 640, accent, "middle"))
        out.append("</g>")
    out.append(f'<path d="M40 665h1280" stroke="{LINE}" stroke-width="2"/>')
    out.append(text(40, 711, "Recorded replay", 24, 710))
    out.append(text(40, 742, "BROWSER", 15, 700, "#52706a", spacing=1.8))
    out.append(text(373, 711, "Saved views  →  GPT-6.3  →  Inspect, advance or stop", 23, 670))
    out.append(
        text(
            373,
            743,
            "The player follows recorded Isaac Sim footage. It has no motor interface.",
            19,
            490,
            "#445954",
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    svg = build()
    (ASSETS / "architecture.svg").write_text(svg)
    output = ROOT / "auscultation/docs/figures/model_architecture.png"
    output.write_bytes(
        resvg_py.svg_to_bytes(
            svg_string=svg, zoom=2, font_files=[str(ASSETS / "fonts/Manrope-Variable.ttf")]
        )
    )
