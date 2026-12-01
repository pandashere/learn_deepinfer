#!/usr/bin/env python3
"""Figures that need a time/proportion axis (gantt / budget).

`tools/diagram.py` knows three kinds: arch (layered boxes), flow (sequence of
instantaneous calls) and tree. Neither can express "these two things run at the
same time" or "this 2048-token budget is split 952/1096", which is exactly what
figure 7-3 (overlap Gantt) and figure 7-4 (chunk budget ledger) have to say.
This script reads their `.spec.json` (type "gantt" / "budget") and draws them
directly, reusing the course palette and fonts from `docs/diagram-style.md`.

Usage (from the repo root):
    python3 tools/custom_figs.py <spec.json> -o <out.svg>

The spec's "type" field selects the renderer: "gantt" (concurrent lanes over
time) or "budget" (a per-step token budget bar). Both reuse the palette and
fonts of docs/diagram-style.md; everything else goes through tools/diagram.py.
"""

import json
from pathlib import Path

BG = "#0e1118"
PANEL = "#141924"
PANEL_2 = "#1a2130"
BORDER = "#2a3548"
TEXT = "#e4e9f1"
DIM = "#97a3b4"
MUTE = "#5f6b7d"
ACCENT = "#ff7a3c"
ACCENT_2 = "#ffb86b"
BLUE = "#58a6ff"
GREEN = "#3fb950"
PURPLE = "#bc8cff"
YELLOW = "#d29922"
RED = "#f85149"

COLORS = {"accent": ACCENT, "blue": BLUE, "green": GREEN, "purple": PURPLE,
          "yellow": YELLOW, "dim": DIM, "mute": MUTE}

FONT = "-apple-system, 'Segoe UI', system-ui, 'Noto Sans SC', 'Microsoft YaHei', sans-serif"
MONO = "ui-monospace, 'JetBrains Mono', 'Cascadia Code', Consolas, monospace"


def esc(t):
    return (str(t).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


# Keep the same course-wide font bump as tools/diagram.py (SCALE = 1.12) so a
# gantt sitting next to an arch figure has identical text weight.
SCALE = 1.12


def fs(size):
    return round(size * SCALE, 1)


def header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
        f"<title>{esc(title)}</title>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ACCENT}"/></marker>',
        "</defs>",
        f'<text x="28" y="40" font-size="{fs(20)}" font-weight="650" fill="{TEXT}">{esc(title)}</text>',
        f'<text x="28" y="64" font-size="{fs(12.5)}" fill="{DIM}">{esc(subtitle)}</text>',
        f'<line x1="28" y1="78" x2="{w - 28}" y2="78" stroke="{BORDER}" stroke-width="1"/>',
    ]


def text(x, y, s, size=12, color=TEXT, anchor="start", mono=False, weight="500", opacity=1.0):
    fam = MONO if mono else FONT
    return (
        f'<text x="{x}" y="{y}" font-size="{fs(size)}" font-family="{fam}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" dominant-baseline="central" opacity="{opacity}">'
        f"{esc(s)}</text>"
    )


def rect(x, y, w, h, fill, stroke=BORDER, rx=6, opacity=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1" opacity="{opacity}"{d}/>'
    )


def fig3(spec):
    W, H = 1180, 620
    left, right = 210, 1120
    unit = (right - left) / 7.0
    out = header(W, H, spec["title"], spec["subtitle"])

    def X(t):
        return left + t * unit

    for t in range(8):
        x = X(t)
        out.append(f'<line x1="{x}" y1="100" x2="{x}" y2="480" stroke="{BORDER}" '
                   f'stroke-width="1" stroke-dasharray="2 6" opacity="0.55"/>')
        out.append(text(x, 112, f"t{t}", 10.5, MUTE, "middle", mono=True))

    lane_y = [150, 250, 350]
    for lane, y in zip(spec["lanes"], lane_y):
        out.append(rect(28, y - 6, 170, 58, PANEL, BORDER))
        out.append(text(36, y + 10, lane["name"], 12.5, COLORS[lane["color"]], mono=True, weight="650"))
        out.append(text(36, y + 30, lane["sub"], 10, DIM))

    band = spec["band"]
    x0, x1 = X(band["t0"]), X(band["t1"])
    out.append(rect(x0, 132, x1 - x0, 300, ACCENT, ACCENT, rx=8, opacity=0.06, dash="4 5"))
    out.append(text(x0 + 6, 470, band["label"], 11, ACCENT_2, "start", weight="600"))

    for b in spec["bars"]:
        y = lane_y[b["lane"]]
        color = COLORS[b["color"]]
        xa, xb = X(b["t0"]), X(b["t1"])
        out.append(rect(xa, y, xb - xa, 40 if b["lane"] < 2 else 34, color, color, rx=7,
                        opacity=b.get("opacity", 0.25)))
        out.append(text((xa + xb) / 2, y + 20, b["label"], 11.5, TEXT, "middle", weight="600"))
        if b.get("note"):
            out.append(text((xa + xb) / 2, y + 55, b["note"], 10, DIM, "middle", mono=True))

    sync = spec["sync"]
    sx = X(sync["t"])
    out.append(f'<line x1="{sx}" y1="128" x2="{sx}" y2="466" stroke="{YELLOW}" '
               f'stroke-width="1.4" stroke-dasharray="5 5"/>')
    out.append(f'<circle cx="{sx}" cy="128" r="4" fill="{YELLOW}"/>')
    out.append(text(sx + 8, 128, sync["label"], 10.5, YELLOW))

    cn = spec["copy_note"]
    out.append(text(X(cn["t"]), cn["y"], cn["label"], 10, DIM, "middle"))
    for i, note in enumerate(spec["notes"]):
        out.append(text(left, 500 + i * 22, note, 11.5, DIM if i < 2 else MUTE))

    # animated playhead: a dot + a sweeping line, paused frame still readable
    out.append(
        f'<circle r="5" fill="{ACCENT_2}" opacity="0.95">'
        f'<animateMotion dur="9s" repeatCount="indefinite" keyPoints="0;1;1" keyTimes="0;0.85;1" '
        f'calcMode="linear" path="M{left},98 L{right},98"/></circle>'
    )
    out.append(
        f'<line x1="{left}" y1="100" x2="{left}" y2="470" stroke="{ACCENT_2}" stroke-width="1.2" opacity="0.5">'
        f'<animate attributeName="x1" values="{left};{right};{right}" dur="9s" repeatCount="indefinite"/>'
        f'<animate attributeName="x2" values="{left};{right};{right}" dur="9s" repeatCount="indefinite"/>'
        f"</line>"
    )
    out.append("</svg>")
    return "\n".join(out)


def fig4(spec):
    W, H = 1180, 772
    out = header(W, H, spec["title"], spec["subtitle"])
    bx, bw = 96, 470
    top, step_h = 132, 84
    scale = bw / 2048.0
    for i, st in enumerate(spec["steps"]):
        y = top + i * step_h
        out.append(text(32, y + 22, st["name"], 13, TEXT, "start", mono=True, weight="700"))
        out.append(text(32, y + 40, f"累计 {st['cum']}", 9.5, MUTE, "start", mono=True))
        out.append(rect(bx, y + 6, bw, 32, PANEL_2, BORDER, rx=6))
        if st["segs"]:
            x = bx
            used = 0
            for label, n, color in st["segs"]:
                w = n * scale
                out.append(rect(x, y + 6, w, 32, COLORS[color], COLORS[color], rx=5, opacity=0.26))
                out.append(text(x + w / 2, y + 22, label, 11, TEXT, "middle", mono=True))
                x += w
                used += n
            if used < 2048:
                out.append(text((x + bx + bw) / 2, y + 22, f"空闲 {2048 - used}", 10.5, MUTE,
                                "middle", mono=True))
        else:
            out.append(text(bx + bw / 2, y + 22, "decode 步：不占 prefill 预算，只分配 2 个槽位",
                            10.5, DIM, "middle"))
        out.append(rect(620, y + 4, 380, 36, PANEL if i % 2 == 0 else BG, BORDER, rx=6))
        out.append(text(628, y + 22, f"行：{st['rows']}", 10.5, DIM, "start", mono=True))
        out.append(text(716, y + 22, f"存活 {st['alive']}", 11.5, TEXT, "start", mono=True, weight="600"))
        if st.get("reject"):
            out.append(text(830, y + 22, st["reject"], 10.5, RED, "start"))

    out.append(text(620, top - 18, "请求行与步末存活（KV token）", 11, DIM, weight="600"))
    out.append(text(620, top + len(spec["steps"]) * step_h + 6, spec["peak_note"], 10.5, ACCENT_2))
    out.append(text(620, top + len(spec["steps"]) * step_h + 26, spec["sum_note"], 10.5, DIM))

    ly = top + len(spec["steps"]) * step_h + 56
    for j, (label, color) in enumerate([("A", BLUE), ("B", GREEN), ("C", PURPLE), ("空闲预算", MUTE)]):
        x = 96 + j * 150
        out.append(rect(x, ly, 14, 12, color, color, rx=3, opacity=0.3))
        out.append(text(x + 22, ly + 6, label, 10.5, DIM))
    out.append(text(96, ly + 34, spec["row_note"], 10.5, DIM))
    out.append("</svg>")
    return "\n".join(out)


def main():
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    kind = spec.get("type")
    if kind == "gantt":
        svg = fig3(spec)
    elif kind == "budget":
        svg = fig4(spec)
    else:
        ap.error(f"unsupported type {kind!r} (expected gantt or budget)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
