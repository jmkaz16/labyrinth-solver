"""Writes index.html from src/page.html and the figures of src/figures.json and src/data.json."""
import json
import math
from pathlib import Path

root = Path(__file__).parent
fig = json.loads((root / "figures.json").read_text(encoding="utf-8"))
run = json.loads((root / "data.json").read_text(encoding="utf-8"))["run"]


def line(pts):
    return "M" + "L".join(f"{x:g} {y:g}" for x, y in pts)


arrows, t = [], 0.4
for s, x, y, pitch, roll in run:                      # one arrow about every 0.4 s
    dx, dy = roll * 24, -pitch * 24
    if s < t or math.hypot(dx, dy) < 9:
        continue
    t, a, ex, ey = s + 0.42, math.atan2(dy, dx), x + dx, y + dy
    (hx, hy), (kx, ky) = [(ex - 9 * math.cos(a + k), ey - 9 * math.sin(a + k)) for k in (0.6, -0.6)]
    arrows.append(f'<path d="M{x:.0f} {y:.0f}L{ex:.0f} {ey:.0f}M{hx:.0f} {hy:.0f}L{ex:.0f} {ey:.0f}L{kx:.0f} {ky:.0f}"/>')

values = dict(FREE=fig["free"], PATH=line(fig["path"]), TRACK=line([r[1:3] for r in run[::3]]), ARROWS="".join(arrows),
              LEGS=json.dumps(fig["legs"]), CORNERS=json.dumps([[round(v, 1) for v in c] for c in fig["corners"]]))
out = (root / "page.html").read_text(encoding="utf-8")
for k, v in values.items():
    out = out.replace(f"@@{k}@@", v)
(root.parent / "index.html").write_text(out, encoding="utf-8", newline="\n")
