"""Rendering and drawing helpers shared by the two demo recorders."""
import math
import os
import re

import cv2
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

from causal_core.verify import delivery

INK, SUB, WHITE = (24, 24, 24), (90, 90, 88), (255, 255, 255)
BLUE, ORANGE, GREEN, YELLOW = (42, 120, 214), (235, 104, 52), (40, 170, 80), (250, 200, 40)
LIGHT = [0.35, -0.5, 1.0]
TARGET_RGBA = [0.92, 0.10, 0.10, 1.0]
PIECE_RGBA = [0.15, 0.45, 0.95, 1.0]
NEUTRAL = [(0.78, 0.76, 0.72), (0.66, 0.65, 0.62), (0.86, 0.84, 0.79), (0.72, 0.70, 0.66), (0.60, 0.60, 0.58),
           (0.82, 0.79, 0.73), (0.70, 0.68, 0.63), (0.90, 0.88, 0.84)]
DIRV = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1),
        "+x+y": (0.7071, 0.7071), "-x-y": (-0.7071, -0.7071), "-x+y": (-0.7071, 0.7071), "+x-y": (0.7071, -0.7071)}
ARROW = {"+x": "→", "-x": "←", "+y": "↑", "-y": "↓",
         "+x+y": "↗", "-x-y": "↙", "-x+y": "↖", "+x-y": "↘"}
STROKE_M = 0.07

_FONT_DIR = "/usr/share/fonts/truetype/dejavu"
_HAS_DEJAVU = os.path.exists(os.path.join(_FONT_DIR, "DejaVuSans.ttf"))


def font(size, bold=False):
    if _HAS_DEJAVU:
        return ImageFont.truetype(os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


F_BIG, F_MED, F_SMALL, F_TINY = font(30, True), font(24), font(20), font(17)


def parse_action(text):
    m = re.match(r"(pick|push)\((\d+)(?:,([+-][xy](?:[+-][xy])?))?\)", text or "")
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def action_words(text):
    a = parse_action(text)
    if a is None:
        return text or ""
    if a[0] == "pick":
        return f"pick piece {a[1]}"
    return f"push piece {a[1]} {ARROW[a[2]] if _HAS_DEJAVU else a[2]}"


def twin_view(centre_xy, dist, width, height):
    view = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=[float(centre_xy[0]), float(centre_xy[1]), 0.03],
                                               distance=float(dist), yaw=0.0, pitch=-89.5, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(fov=40, aspect=width / height, nearVal=0.05, farVal=3.0)
    return view, proj


def render(view, proj, width, height, scale=1.5, shadow=1):
    rw, rh = int(round(width * scale)), int(round(height * scale))
    img = p.getCameraImage(rw, rh, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER,
                           flags=p.ER_NO_SEGMENTATION_MASK, lightDirection=LIGHT, shadow=shadow)
    bgr = cv2.cvtColor(np.reshape(img[2], (rh, rw, 4))[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    if (rw, rh) != (width, height):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def project(view, proj, xyz, width, height):
    v = np.array(view).reshape(4, 4).T
    q = np.array(proj).reshape(4, 4).T @ (v @ np.array([xyz[0], xyz[1], xyz[2], 1.0]))
    if abs(q[3]) < 1e-9:
        return None
    return int(round((q[0] / q[3] + 1) * 0.5 * width)), int(round((1 - q[1] / q[3]) * 0.5 * height))


def visual_colours(body_ids):
    out = []
    for b in body_ids:
        if b is None:
            continue
        for v in p.getVisualShapeData(int(b)):
            out.append((int(b), int(v[1]), [float(x) for x in v[7]]))
    return out


def set_alpha(colours, alpha):
    for b, link, c in colours:
        p.changeVisualShape(b, link, rgbaColor=[c[0], c[1], c[2], c[3] * alpha])


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")


def to_bgr(image):
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def number(value):
    v = round(float(value), 2)
    text = "0.00" if v == 0 else f"{v:+.2f}"
    return text.replace("-", "\u2212") if _HAS_DEJAVU else text


def panel(draw, x0, y0, x1, y1, alpha=205):
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255, alpha))


def text_panel(draw, x, y, lines, pad=14, alpha=205, right=False):
    """Lines are (text, font, colour); returns the bottom edge of the panel."""
    width = max(draw.textlength(t, font=f) for t, f, _ in lines)
    height = sum(f.size + 8 for _, f, _ in lines)
    x0 = x - width - 2 * pad if right else x
    panel(draw, x0, y, x0 + width + 2 * pad, y + height + pad, alpha)
    yy = y + pad // 2
    for t, f, col in lines:
        draw.text((x0 + pad, yy), t, font=f, fill=col)
        yy += f.size + 8
    return y + height + pad


def draw_bars(draw, x, y, w, exposure, burial, burial0, tau):
    """Exposure of the target with the rescue threshold and burial depth relative to its initial value."""
    h = 13
    e = 0.0 if exposure is None or math.isnan(exposure) else max(0.0, min(1.0, float(exposure)))
    draw.text((x, y), f"Exposure E  {e:.2f}", font=F_SMALL, fill=INK)
    draw.rectangle([x, y + 30, x + w, y + 30 + h], fill=(222, 221, 216, 255))
    draw.rectangle([x, y + 30, x + int(w * e), y + 30 + h], fill=(GREEN if e >= tau else BLUE) + (255,))
    tx = x + int(w * tau)
    draw.line([tx, y + 25, tx, y + 35 + h], fill=INK + (255,), width=2)
    draw.text((tx + 5, y + 3), "\u03c4" if _HAS_DEJAVU else "tau", font=F_TINY, fill=INK)
    if burial is not None:
        frac = 0.0 if not burial0 else max(0.0, min(1.0, float(burial) / float(burial0)))
        draw.text((x, y + 56), f"Burial depth L  {float(burial):.2f}", font=F_SMALL, fill=INK)
        draw.rectangle([x, y + 86, x + w, y + 86 + h], fill=(222, 221, 216, 255))
        draw.rectangle([x, y + 86, x + int(w * frac), y + 86 + h], fill=ORANGE + (255,))


def _arrow(draw, a, b, colour, width, head=15):
    draw.line([a, b], fill=colour + (255,), width=width)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for s in (0.45, -0.45):
        draw.line([b, (b[0] - head * math.cos(ang - s), b[1] - head * math.sin(ang - s))], fill=colour + (255,), width=width)


def decision_rows(info):
    """Checked candidates of one decision in the order of the ranker."""
    rows = []
    for i, r in ((info or {}).get("verified") or {}).items():
        a = parse_action(r["action"])
        if a is None:
            continue
        two = r.get("two_step")
        rows.append(dict(rank=int(r.get("rank", 0)), kind=a[0], piece=a[1], dir=a[2], action=r["action"],
                         delta=delivery(r), trap=bool(r["trap"]), executed=int(i) == int(info.get("chosen", -1)),
                         two_step=(float(two["value"]) if two else None)))
    return sorted(rows, key=lambda r: r["rank"])


def decision_case(info, rows):
    if not rows:
        return ""
    if info.get("stuck"):
        return "flat state: decided by the two-step look-ahead"
    first = next((r for r in rows if r["rank"] == 0), None)
    return "first choice of the ranker " + ("confirmed" if first is not None and first["executed"] else "corrected")


def mark_candidates(bgr, view, proj, rows, target_id=None):
    """Draws the checked candidates on a view of the pile: arrows for pushes, rings for picks, the rank of each."""
    height, width = bgr.shape[:2]
    image = to_pil(bgr)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if target_id is not None:
        pos = np.array(p.getBasePositionAndOrientation(int(target_id))[0])
        c, e = project(view, proj, pos, width, height), project(view, proj, pos + [0.045, 0, 0], width, height)
        if c and e:
            r = abs(e[0] - c[0])
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(255, 255, 255, 255), width=5)
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(214, 40, 40, 255), width=2)
    for r in sorted(rows, key=lambda r: r["executed"]):
        pos = p.getBasePositionAndOrientation(r["piece"])[0]
        top = float(p.getAABB(r["piece"])[1][2])
        colour = YELLOW if r["executed"] else (ORANGE if r["trap"] else WHITE)
        thick = 7 if r["executed"] else 4
        a = project(view, proj, [pos[0], pos[1], top], width, height)
        if a is None:
            continue
        if r["kind"] == "push":
            dv = DIRV[r["dir"]]
            b = project(view, proj, [pos[0] + STROKE_M * dv[0], pos[1] + STROKE_M * dv[1], top], width, height)
            if r["executed"]:
                _arrow(d, a, b, INK, thick + 4, head=19)
            _arrow(d, a, b, colour, thick, head=17 if r["executed"] else 15)
            tip = (b[0] + 8, b[1] - 12)
        else:
            rad = 30 if r["executed"] else 22
            if r["executed"]:
                d.ellipse([a[0] - rad - 2, a[1] - rad - 2, a[0] + rad + 2, a[1] + rad + 2], outline=INK + (255,), width=thick + 4)
            d.ellipse([a[0] - rad, a[1] - rad, a[0] + rad, a[1] + rad], outline=colour + (255,), width=thick)
            tip = (a[0] + rad + 4, a[1] - rad - 6)
        d.text(tip, str(r["rank"] + 1), font=F_SMALL, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return to_bgr(Image.alpha_composite(image, layer))


SIDE = 420


def with_sidebar(view_bgr, scene, heading, note="", rows=(), case="", action="", phase="",
                 exposure=None, burial=None, burial0=None, tau=0.9):
    """The view of the digital twin with a column of text on its left: scene, decision, action, measures."""
    height = view_bgr.shape[0]
    side = Image.new("RGB", (SIDE, height), (246, 245, 241))
    d = ImageDraw.Draw(side)
    x = 22
    d.text((x, 18), "Digital twin", font=F_MED, fill=BLUE)
    d.text((x, 50), scene, font=F_SMALL, fill=SUB)
    d.line([x, 86, SIDE - x, 86], fill=(206, 205, 200), width=2)
    y = 100
    d.text((x, y), heading, font=F_BIG, fill=INK)
    y += 44
    if note:
        d.text((x, y), note, font=F_TINY, fill=SUB)
        y += 30
    for r in rows:
        if r["executed"]:
            d.rectangle([x - 12, y - 2, x - 6, y + 20], fill=YELLOW)
        colour = INK if r["executed"] else (ORANGE if r["trap"] else SUB)
        f = font(17, bold=r["executed"])
        d.text((x, y), str(r["rank"] + 1), font=f, fill=colour)
        d.text((x + 26, y), action_words(r["action"]), font=f, fill=colour)
        d.text((x + 196, y), ("\u03b4 " if _HAS_DEJAVU else "d ") + number(r["delta"]), font=f, fill=colour)
        if r["two_step"] is not None:
            d.text((x + 276, y), "2 steps " + number(r["two_step"]), font=F_TINY, fill=colour)
        elif r["trap"]:
            d.text((x + 276, y), "trap", font=F_TINY, fill=colour)
        y += 25
    if case:
        y += 6
        d.text((x, y), case, font=F_TINY, fill=BLUE)
        y += 26
    if rows:
        d.text((x, y), "yellow: executed, orange: trap", font=font(15), fill=SUB)
        y += 22
        d.text((x, y), ("\u03b4" if _HAS_DEJAVU else "d") + ": delivery measured in the twin", font=font(15), fill=SUB)
    if action:
        d.text((x, height - 236), action, font=F_MED, fill=INK)
    if phase:
        d.text((x, height - 202), phase, font=F_SMALL, fill=SUB)
    d.line([x, height - 160, SIDE - x, height - 160], fill=(206, 205, 200), width=2)
    draw_bars(d, x, height - 146, SIDE - 2 * x, exposure, burial, burial0, tau)
    return np.hstack([cv2.cvtColor(np.array(side), cv2.COLOR_RGB2BGR), view_bgr])


def draw_status(bgr, title, subtitle, phase, exposure, burial, burial0, tau):
    """Frame of an arm action: what is executed (top left), the phase (bottom left), the two measures (bottom right)."""
    height, width = bgr.shape[:2]
    image = to_pil(bgr)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if title:
        lines = [(title, F_BIG, INK)]
        if subtitle:
            lines.append((subtitle, F_MED, BLUE))
        text_panel(d, 18, 16, lines)
    if phase:
        text_panel(d, 18, height - 58, [(phase, F_SMALL, SUB)], pad=12)
    panel(d, width - 300, height - 134, width - 16, height - 14)
    draw_bars(d, width - 286, height - 126, 256, exposure, burial, burial0, tau)
    return to_bgr(Image.alpha_composite(image, layer))


def encode(frames_dir, out, fps=30):
    import subprocess
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frames_dir, "f%05d.jpg"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
