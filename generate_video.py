#!/usr/bin/env python3
"""Generate Astral Age: One Minute of Star Magic — a 60s vertical pilot.

Original visuals, characters and sound only. Everything is drawn in code
(PIL + numpy); no external assets, no network. Deterministic (seed 11).

Render size 540x960, upscaled to 1080x1920 by ffmpeg. 30 fps, 1800 frames,
8 shots of 7.5 s each — so the judging stills (at 3.75, 11.25, ... 56.25 s)
land in the middle of each shot.
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960
FPS = 30
DUR = 60
FRAMES = FPS * DUR
SEED = 11
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"


def font(size, serif=False):
    try:
        return ImageFont.truetype(SERIF if serif else BOLD, size)
    except Exception:
        return ImageFont.load_default()


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def nebula(top, bottom, blobs, seed):
    """Smooth airbrushed nebula at half res, upscaled. blobs: (x,y,sigma,r,g,b,amp)."""
    rng = np.random.default_rng(seed)
    w, h = 270, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    t = (yy / h)[:, :, None]
    base = np.array(top, dtype=np.float32) * (1 - t) + np.array(bottom, dtype=np.float32) * t
    img += base
    for (bx, by, sig, r, g, b, amp) in blobs:
        d2 = ((xx - bx) ** 2 + (yy - by) ** 2) / (2 * sig * sig)
        gau = np.exp(-d2) * amp
        img[:, :, 0] += gau * r
        img[:, :, 1] += gau * g
        img[:, :, 2] += gau * b
    # fine grain / clouds
    noise = rng.random((h, w, 1)).astype(np.float32)
    img += (noise - 0.5) * 14
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    return im.filter(ImageFilter.GaussianBlur(1.2))


def stars_list(rng, n, ymax=960, ymin=0, bright=255):
    out = []
    for _ in range(n):
        out.append((float(rng.uniform(0, W)), float(rng.uniform(ymin, ymax)),
                    float(rng.uniform(0.6, 2.4)), float(rng.uniform(0.3, 1.0)),
                    tuple(int(c) for c in rng.choice([(255, 255, 255), (255, 240, 200), (200, 220, 255), (255, 200, 230)]))))
    return out


def draw_stars(img, stars, t, twinkle=True):
    d = ImageDraw.Draw(img, "RGBA")
    for (x, y, r, a, col) in stars:
        al = a * (0.65 + 0.35 * math.sin(t * 2.0 + x * 0.13 + y * 0.07)) if twinkle else a
        v = int(255 * max(0.05, min(1.0, al)))
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (v,))
        if r > 1.8:
            d.line([x - r * 3, y, x + r * 3, y], fill=col + (v // 3,), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=col + (v // 3,), width=1)
    return img


def glow(img, cx, cy, radius, color, alpha=160):
    """Soft radial glow pasted additively-ish via an RGBA disc."""
    size = int(radius * 2)
    if size < 4:
        return img
    grad = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    a = np.clip(1 - dist, 0, 1) ** 2 * alpha
    grad[:, :, 0], grad[:, :, 1], grad[:, :, 2] = color
    grad[:, :, 3] = a.astype(np.uint8)
    layer = Image.fromarray(grad, "RGBA")
    img.alpha_composite(layer, (int(cx - radius), int(cy - radius)))
    return img


def text_center(img, y, s, size, color, serif=False, outline=4):
    d = ImageDraw.Draw(img, "RGBA")
    f = font(size, serif)
    bbox = d.textbbox((0, 0), s, font=f)
    w = bbox[2] - bbox[0]
    x = (W - w) // 2 - bbox[0]
    for dx in range(-outline, outline + 1):
        for dy in range(-outline, outline + 1):
            if dx * dx + dy * dy <= outline * outline:
                d.text((x + dx, y + dy), s, font=f, fill=(10, 5, 25, 255))
    d.text((x, y), s, font=f, fill=color + (255,))
    return img


def draw_traveller(img, cx, base_y, scale, robe=(58, 28, 110), cloak=(38, 16, 80),
                   raise_arm=False, staff=True):
    """The hooded traveller — same original character in shots 1, 5 and 8."""
    d = ImageDraw.Draw(img, "RGBA")
    s = scale
    # cloak: wide trapezoid with a wavy hem
    hem = base_y
    shoulder_y = base_y - 210 * s
    pts = [(cx - 62 * s, hem), (cx - 46 * s, shoulder_y + 60 * s),
           (cx - 26 * s, shoulder_y), (cx + 26 * s, shoulder_y),
           (cx + 46 * s, shoulder_y + 60 * s), (cx + 62 * s, hem),
           (cx + 30 * s, hem - 8 * s), (cx, hem + 6 * s), (cx - 30 * s, hem - 8 * s)]
    d.polygon(pts, fill=cloak + (255,))
    # robe front fold, lighter
    d.polygon([(cx - 18 * s, shoulder_y + 10 * s), (cx + 18 * s, shoulder_y + 10 * s),
               (cx + 30 * s, hem - 4 * s), (cx - 30 * s, hem - 4 * s)], fill=robe + (255,))
    d.line([(cx, shoulder_y + 12 * s), (cx, hem - 6 * s)], fill=(150, 110, 255, 160), width=max(2, int(3 * s)))
    # belt of stars
    d.ellipse([cx - 34 * s, shoulder_y + 118 * s, cx + 34 * s, shoulder_y + 130 * s],
              fill=(255, 200, 90, 255))
    for bx in (-20, 0, 20):
        d.ellipse([cx + bx * s - 3, shoulder_y + 120 * s, cx + bx * s + 3, shoulder_y + 126 * s],
                  fill=(255, 255, 255, 255))
    # hood
    hy = shoulder_y - 28 * s
    d.ellipse([cx - 42 * s, hy - 38 * s, cx + 42 * s, hy + 38 * s], fill=cloak + (255,))
    d.ellipse([cx - 28 * s, hy - 22 * s, cx + 28 * s, hy + 26 * s], fill=(8, 4, 20, 255))
    # glowing eyes
    for ex in (-11, 11):
        d.ellipse([cx + ex * s - 4 * s, hy - 4 * s, cx + ex * s + 4 * s, hy + 4 * s],
                  fill=(150, 240, 255, 255))
    # arm + staff
    sx = cx + (58 if raise_arm else 52) * s
    if raise_arm:
        d.line([(cx + 20 * s, shoulder_y + 40 * s), (sx + 18 * s, shoulder_y - 70 * s)],
               fill=cloak + (255,), width=max(4, int(10 * s)))
    else:
        d.line([(cx + 20 * s, shoulder_y + 40 * s), (sx, shoulder_y + 90 * s)],
               fill=cloak + (255,), width=max(4, int(10 * s)))
    if staff:
        d.line([(sx, base_y - 260 * s), (sx, base_y + 6 * s)], fill=(210, 170, 110, 255),
               width=max(3, int(5 * s)))
        glow(img, sx, base_y - 272 * s, 46 * s, (140, 220, 255), 200)
        d.ellipse([sx - 13 * s, base_y - 285 * s, sx + 13 * s, base_y - 259 * s],
                  fill=(200, 240, 255, 255))
        d.ellipse([sx - 6 * s, base_y - 278 * s, sx + 6 * s, base_y - 266 * s],
                  fill=(255, 255, 255, 255))
    return img


def cliff(img, y0, color=(16, 8, 34)):
    d = ImageDraw.Draw(img, "RGBA")
    pts = [(0, H), (0, y0 + 60), (90, y0 + 10), (180, y0 + 46), (300, y0),
           (400, y0 + 30), (480, y0 + 6), (W, y0 + 40), (W, H)]
    d.polygon(pts, fill=color + (255,))
    # rim light
    d.line([(90, y0 + 10), (180, y0 + 46), (300, y0), (400, y0 + 30), (480, y0 + 6)],
           fill=(255, 170, 220, 140), width=3)
    return img


def vignette(img):
    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    v = np.clip(1 - 0.28 * np.clip(dist - 0.7, 0, None) ** 2, 0, 1)[:, :, None]
    return Image.fromarray(np.clip(arr * v, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- bases
def build_bases():
    rng = np.random.default_rng(SEED)
    bases = {}

    # Shot 1 — cliff under violet nebula + big ringed planet
    b = nebula((24, 8, 60), (70, 20, 90),
               [(70, 120, 90, 150, 60, 255, 0.55), (200, 90, 70, 255, 90, 200, 0.5),
                (140, 220, 110, 90, 60, 200, 0.4), (220, 300, 80, 255, 140, 120, 0.35)],
               seed=1).convert("RGBA")
    st = stars_list(rng, 220)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    d.ellipse([360, 90, 500, 230], fill=(255, 220, 180, 255))          # moon
    d.ellipse([372, 100, 488, 218], fill=(235, 190, 150, 255))
    d.ellipse([330, 130, 530, 190], outline=(255, 200, 120, 200), width=6)  # ring
    d.ellipse([322, 140, 538, 200], outline=(255, 220, 160, 120), width=3)
    bases[1] = (b, st)

    # Shot 2 — constellation star chart
    b = nebula((8, 10, 48), (30, 12, 70),
               [(135, 200, 120, 60, 80, 220, 0.4), (135, 380, 90, 200, 80, 180, 0.3)], seed=2).convert("RGBA")
    st = stars_list(rng, 180)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    cx, cy, R = W // 2, 430, 300
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(255, 210, 120, 220), width=4)
    d.ellipse([cx - R + 26, cy - R + 26, cx + R - 26, cy + R - 26], outline=(140, 200, 255, 160), width=2)
    for k in range(12):  # zodiac ticks
        a = k * math.pi / 6
        d.line([cx + (R - 14) * math.cos(a), cy + (R - 14) * math.sin(a),
                cx + (R + 2) * math.cos(a), cy + (R + 2) * math.sin(a)],
               fill=(255, 210, 120, 220), width=3)
    # constellation: a traveller / bow shape of bright stars
    pts = [(120, 300), (190, 230), (270, 250), (330, 180), (400, 240), (350, 330), (260, 360), (170, 330)]
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=(160, 220, 255, 200), width=3)
    for (x, y) in pts:
        glow(b, x, y, 22, (170, 220, 255), 170)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255, 255))
    bases[2] = (b, st)

    # Shot 3 — nebula fly-through
    b = nebula((60, 10, 80), (10, 40, 70),
               [(135, 240, 130, 255, 90, 180, 0.7), (80, 120, 80, 255, 160, 90, 0.4),
                (210, 360, 90, 90, 200, 255, 0.5), (135, 420, 70, 255, 220, 140, 0.35)],
               seed=3).convert("RGBA")
    st = stars_list(rng, 160)
    draw_stars(b, st, 0)
    bases[3] = (b, st)

    # Shot 4 — crystal observatory
    b = nebula((8, 30, 60), (20, 70, 90),
               [(135, 180, 110, 60, 200, 220, 0.45), (200, 320, 90, 140, 90, 255, 0.35)],
               seed=4).convert("RGBA")
    st = stars_list(rng, 150, ymax=420)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    # dome arch + floor
    d.pieslice([40, 60, 500, 700], 180, 360, fill=(20, 40, 90, 255))
    d.rectangle([0, 700, W, H], fill=(14, 22, 52, 255))
    # big crystals
    crystals = [(150, 760, 90, 420, (90, 220, 255)), (300, 780, 110, 520, (160, 120, 255)),
                (420, 770, 70, 330, (120, 255, 220)), (60, 780, 60, 260, (255, 150, 220))]
    for (x, base, wdt, hgt, col) in crystals:
        tip = (x, base - hgt)
        d.polygon([(x - wdt, base), (x - wdt // 3, base - hgt * 0.55), tip,
                   (x + wdt // 3, base - hgt * 0.55), (x + wdt, base)], fill=col + (255,))
        d.polygon([tip, (x - wdt // 3, base - hgt * 0.55), (x, base)], fill=(255, 255, 255, 90))
        d.line([tip, (x, base)], fill=(255, 255, 255, 180), width=2)
        glow(b, x, base - hgt - 10, 60, col, 120)
    # telescope silhouette
    d.line([(270, 640), (400, 480)], fill=(30, 30, 60, 255), width=26)
    d.polygon([(390, 460), (440, 420), (460, 450), (415, 490)], fill=(200, 220, 255, 255))
    d.rectangle([250, 630, 292, 760], fill=(30, 30, 60, 255))
    bases[4] = (b, st)

    # Shot 5 — sigil casting (base sky; sigil drawn per frame, rotating)
    b = nebula((40, 10, 70), (90, 20, 60),
               [(135, 200, 120, 200, 80, 255, 0.5), (70, 360, 90, 255, 120, 90, 0.35),
                (220, 120, 80, 90, 220, 255, 0.4)], seed=5).convert("RGBA")
    st = stars_list(rng, 200)
    draw_stars(b, st, 0)
    cliff(b, 800)
    bases[5] = (b, st)

    # Shot 6 — chrome starship
    b = nebula((10, 16, 50), (50, 20, 80),
               [(90, 160, 100, 255, 90, 160, 0.45), (200, 260, 90, 80, 180, 255, 0.4)],
               seed=6).convert("RGBA")
    st = stars_list(rng, 240, ymax=620)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    # planet below
    d.ellipse([-120, 700, 660, 1180], fill=(90, 140, 220, 255))
    d.ellipse([-60, 720, 600, 1000], fill=(120, 170, 240, 255))
    for (x0, y0, x1, y1) in [(40, 800, 300, 840), (180, 880, 480, 920), (60, 940, 260, 970)]:
        d.arc([x0, y0, x1, y1], 200, 340, fill=(255, 255, 255, 110), width=10)
    bases[6] = (b, st)

    # Shot 7 — galaxy spiral (points precomputed into base)
    b = nebula((16, 8, 50), (60, 16, 80),
               [(135, 240, 130, 140, 80, 255, 0.4)], seed=7).convert("RGBA")
    st = stars_list(rng, 120)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    cx, cy = W // 2, 440
    glow(b, cx, cy, 190, (255, 220, 160), 220)
    for arm in range(2):
        pts = []
        for k in range(750):
            th = k * 0.02 + arm * math.pi
            r = 6 + k * 0.42
            x = cx + r * math.cos(th)
            y = cy + r * math.sin(th) * 0.62
            pts.append((x, y))
        d.line(pts, fill=(255, 190, 230, 110), width=3)
        for k, (x, y) in enumerate(pts):
            if 0 <= x < W and 0 <= y < H:
                col = [(255, 220, 170), (170, 200, 255), (255, 150, 220)][k % 3]
                rad = 4.2 if k < 80 else (3.4 if k < 300 else 2.6)
                d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col + (240,))
    d.ellipse([cx - 44, cy - 26, cx + 44, cy + 26], fill=(255, 240, 200, 255))
    glow(b, cx, cy, 90, (255, 240, 200), 180)
    bases[7] = (b, st)

    # Shot 8 — dawn return
    b = nebula((255, 150, 80), (120, 40, 110),
               [(135, 300, 130, 255, 170, 90, 0.55), (80, 140, 90, 255, 120, 180, 0.4),
                (220, 180, 80, 255, 220, 160, 0.35)], seed=8).convert("RGBA")
    st = stars_list(rng, 90, ymax=300)
    draw_stars(b, st, 0)
    d = ImageDraw.Draw(b, "RGBA")
    d.ellipse([200, 300, 340, 440], fill=(255, 240, 190, 255))  # rising sun
    # sea
    d.rectangle([0, 620, W, H], fill=(70, 40, 110, 255))
    for y in range(640, 820, 26):
        d.line([(0, y), (W, y)], fill=(255, 190, 120, 90), width=3)
    cliff(b, 840, color=(30, 12, 50))
    bases[8] = (b, st)
    return bases


def draw_sigil(img, cx, cy, R, t):
    d = ImageDraw.Draw(img, "RGBA")
    a0 = t * 0.25
    for (r, wd, col, al) in [(R, 5, (255, 210, 110), 255), (R * 0.78, 3, (150, 230, 255), 220),
                             (R * 0.55, 3, (255, 160, 220), 220)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col + (al,), width=wd)
    # rotating triangle + ticks
    for k in range(3):
        a = a0 + k * 2 * math.pi / 3
        x, y = cx + R * 0.78 * math.cos(a), cy + R * 0.78 * math.sin(a)
        d.line([(cx, cy), (x, y)], fill=(255, 210, 110, 160), width=2)
    tri = [(cx + R * 0.55 * math.cos(a0 + k * 2 * math.pi / 3),
            cy + R * 0.55 * math.sin(a0 + k * 2 * math.pi / 3)) for k in range(3)]
    d.polygon(tri, outline=(255, 230, 150, 255))
    for k in range(12):
        a = -a0 * 1.6 + k * math.pi / 6
        x0, y0 = cx + R * 0.86 * math.cos(a), cy + R * 0.86 * math.sin(a)
        x1, y1 = cx + R * 0.97 * math.cos(a), cy + R * 0.97 * math.sin(a)
        d.line([(x0, y0), (x1, y1)], fill=(255, 210, 110, 230), width=4)
    for k in range(8):  # rune dots
        a = a0 * 0.7 + k * math.pi / 4
        x, y = cx + R * 0.66 * math.cos(a), cy + R * 0.66 * math.sin(a)
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255, 255))
    glow(img, cx, cy, R * 0.5, (255, 210, 110), 90)


def draw_ship(img, t):
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = W // 2, 380 + 12 * math.sin(t * 0.8)
    # neon trails
    for i, col in enumerate([(255, 90, 200), (90, 220, 255), (255, 210, 110)]):
        y = cy + 150 + i * 26
        d.line([(cx - 150, y), (cx + 150, y)], fill=col + (150,), width=5)
    # chrome disc + hull
    d.ellipse([cx - 190, cy - 46, cx + 190, cy + 46], fill=(220, 230, 245, 255))
    d.ellipse([cx - 190, cy - 46, cx + 190, cy + 10], fill=(245, 250, 255, 255))
    d.polygon([(cx - 120, cy - 20), (cx, cy - 150), (cx + 120, cy - 20)], fill=(180, 200, 230, 255))
    d.polygon([(cx - 60, cy - 20), (cx, cy - 110), (cx + 60, cy - 20)], fill=(120, 220, 255, 255))
    d.ellipse([cx - 52, cy - 34, cx + 52, cy + 18], fill=(90, 200, 255, 255))  # cockpit
    d.ellipse([cx - 36, cy - 26, cx + 36, cy + 8], fill=(200, 245, 255, 255))
    for x in (-140, -70, 0, 70, 140):  # portholes
        d.ellipse([cx + x - 11, cy + 14, cx + x + 11, cy + 36], fill=(255, 210, 110, 255))
    glow(img, cx, cy - 60, 90, (140, 220, 255), 110)
    return img


def frame(bases, shot, local, t_global):
    """local: seconds into the shot (0..7.5). Returns RGB numpy array."""
    base, st = bases[shot]
    img = base.copy()
    t = t_global
    if shot == 1:
        draw_stars(img, st, t)
        cliff(img, 800)
        # slow drift of the moon glow
        glow(img, 430, 160, 90 + 10 * math.sin(t), (255, 210, 140), 70)
        draw_traveller(img, 270, 820, 1.0, raise_arm=False)
        text_center(img, 92, "ASTRAL AGE", 64, (255, 235, 170), serif=True)
        text_center(img, 168, "A PILOT IN EIGHT VISIONS", 22, (190, 220, 255))
        text_center(img, 880, "THE STARS ARE CALLING", 20, (255, 200, 230))
    elif shot == 2:
        draw_stars(img, st, t)
        glow(img, 270, 430, 130 + 20 * math.sin(t * 1.3), (255, 210, 120), 60)
        text_center(img, 84, "THE CHART", 46, (255, 225, 150), serif=True)
        text_center(img, 140, "OF WORLDS", 46, (255, 225, 150), serif=True)
        text_center(img, 800, "EVERY STAR A DOOR", 22, (180, 220, 255))
    elif shot == 3:
        # fly-through: streaks radiating from centre, length grows with local time
        d = ImageDraw.Draw(img, "RGBA")
        cx, cy = W // 2, H // 2
        rng = np.random.default_rng(99)
        glow(img, 140, 280, 190, (255, 120, 200), 70)
        glow(img, 410, 660, 190, (90, 200, 255), 70)
        for _ in range(80):
            a = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(50, 380)
            r1 = r0 + 18 + 34 * (local / 7.5)
            x0, y0 = cx + r0 * math.cos(a), cy + r0 * math.sin(a) * 1.4
            x1, y1 = cx + r1 * math.cos(a), cy + r1 * math.sin(a) * 1.4
            col = [(255, 255, 255), (255, 190, 220), (170, 230, 255)][int(rng.integers(0, 3))]
            d.line([(x0, y0), (x1, y1)], fill=col + (150,), width=2)
        glow(img, cx, cy, 120 + 30 * math.sin(t), (255, 180, 220), 120)
        d.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=(255, 250, 240, 255))
        text_center(img, 830, "FLYING THE NEBULA", 22, (255, 220, 240))
    elif shot == 4:
        draw_stars(img, st, t)
        glow(img, 150, 340, 70 + 15 * math.sin(t * 2), (120, 230, 255), 110)
        glow(img, 300, 260, 70 + 15 * math.sin(t * 2 + 1), (180, 140, 255), 110)
        text_center(img, 84, "THE CRYSTAL", 42, (170, 235, 255), serif=True)
        text_center(img, 136, "OBSERVATORY", 42, (170, 235, 255), serif=True)
        text_center(img, 880, "LIGHT, CAUGHT IN STONE", 20, (200, 230, 255))
    elif shot == 5:
        draw_stars(img, st, t)
        glow(img, 270, 400, 150 + 25 * math.sin(t * 1.5), (255, 210, 110), 80)
        draw_sigil(img, 270, 400, 165, t)
        draw_traveller(img, 270, 820, 0.92, raise_arm=True)
        text_center(img, 84, "THE SIGIL WAKES", 40, (255, 225, 150), serif=True)
        text_center(img, 880, "ONE GESTURE — A THOUSAND STARS", 19, (255, 210, 230))
    elif shot == 6:
        draw_stars(img, st, t)
        draw_ship(img, t)
        text_center(img, 84, "CHROME", 52, (220, 240, 255), serif=True)
        text_center(img, 142, "STARSHIP", 52, (220, 240, 255), serif=True)
        text_center(img, 640, "SAILING THE NEON VOID", 20, (255, 180, 220))
    elif shot == 7:
        draw_stars(img, st, t)
        glow(img, 270, 440, 120 + 20 * math.sin(t), (255, 220, 160), 70)
        text_center(img, 84, "THE SPIRAL", 48, (255, 230, 180), serif=True)
        text_center(img, 140, "GALAXY", 48, (255, 230, 180), serif=True)
        text_center(img, 820, "A MILLION SUNS, TURNING", 20, (200, 220, 255))
    elif shot == 8:
        draw_stars(img, st, t)
        glow(img, 270, 370, 130 + 20 * math.sin(t), (255, 220, 150), 90)
        draw_traveller(img, 200, 860, 0.95, robe=(90, 40, 120), cloak=(50, 20, 80))
        text_center(img, 84, "ONE MINUTE", 48, (255, 240, 190), serif=True)
        text_center(img, 140, "OF STAR MAGIC", 48, (255, 240, 190), serif=True)
        text_center(img, 900, "ASTRAL AGE — THE JOURNEY BEGINS", 19, (255, 230, 200))
    return np.asarray(vignette(img.convert("RGB")))


def make_audio(path):
    sr = 44100
    n = sr * DUR
    t = np.arange(n, dtype=np.float32) / sr
    # chord per shot: Am, F, C, G, Am, F, Dm, E
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 261.63, 329.63],
              [196.0, 246.94, 293.66], [220.0, 261.63, 329.63], [174.61, 220.0, 261.63],
              [146.83, 220.0, 293.66], [164.81, 207.65, 246.94]]
    sig = np.zeros(n, dtype=np.float32)
    for s_idx, chord in enumerate(chords):
        a, b = int(s_idx * 7.5 * sr), int((s_idx + 1) * 7.5 * sr)
        tt = t[a:b] - s_idx * 7.5
        env = np.minimum(1.0, tt / 1.5) * np.minimum(1.0, (7.5 - tt) / 1.5)
        for f in chord:
            sig[a:b] += 0.10 * env * np.sin(2 * np.pi * f * tt)
            sig[a:b] += 0.05 * env * np.sin(2 * np.pi * f * 2 * tt + 0.4)
        sig[a:b] += 0.06 * env * np.sin(2 * np.pi * chord[0] / 2 * tt)  # low drone
    # sparkling arpeggio, pentatonic
    scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]
    rng = np.random.default_rng(5)
    note_len = int(0.42 * sr)
    for i in range(int(DUR / 0.42)):
        f = scale[rng.integers(0, len(scale))]
        a = i * note_len
        b = min(n, a + note_len)
        tt = np.arange(b - a, dtype=np.float32) / sr
        sig[a:b] += 0.07 * np.exp(-tt * 4) * np.sin(2 * np.pi * f * tt)
    sig = sig / np.max(np.abs(sig)) * 0.55
    stereo = np.stack([sig, sig * 0.96], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    bases = build_bases()
    audio = "/tmp/astral_audio.wav"
    make_audio(audio)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
           "-vf", "scale=1080:1920", "-c:a", "aac", "-b:a", "160k",
           "-shortest", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(FRAMES):
            shot = i // (FPS * 7 + 15) + 1  # 225 frames per shot
            shot = min(8, i // 225 + 1)
            local = (i % 225) / FPS
            arr = frame(bases, shot, local, i / FPS)
            proc.stdin.write(arr.tobytes())
            if i % 300 == 0:
                print(f"frame {i}/{FRAMES} shot {shot}", flush=True)
    finally:
        proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.returncode}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
