"""Buat gambar ilustrasi khusus per produk/paket yang BELUM punya foto asli.

Hasil: static/img/produk/item/<KODE>.jpg
- Skotlet  : contoh bahan sesuai warna & finishing (doff, glossy, chrome, carbon, lembayung, ...)
- Paket    : gabungan foto asli produk penyusun paket (bila ada) + bahan skotlet + jasa pasang
- Lainnya  : ilustrasi khusus (sein flowing, lis velg, reflektor)

Gambar ini hanya cadangan. Begitu foto asli diunggah (menu Foto cepat), foto asli yang dipakai.
Jalankan:  python buat_ilustrasi_produk.py          (hanya yang belum punya foto)
           python buat_ilustrasi_produk.py --semua  (buat ulang untuk semua produk)
"""
import math
import os
import random
import re
import sqlite3
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "wira.db")
OUT = os.path.join(BASE, "static", "img", "produk", "item")
W, H = 800, 600

COLORS = {
    "hitam": "#141518", "putih": "#f2f3f5", "merah": "#d42a35", "biru": "#1f5fd6", "abu": "#7d838c",
    "army": "#4b5a3a", "maroon": "#6e1f2b", "navy": "#1c2b4f", "kuning": "#f2c21b", "hijau": "#1f9d55",
    "ungu": "#6b3fc4", "pink": "#ec6fae", "gold": "#d4a53c", "silver": "#c9ced6", "nardo grey": "#8b8f92",
    "mint green": "#a8e6cf", "lilac": "#c8a8e9", "red": "#b3262f", "grey": "#6f757c", "blue": "#2457b8",
}

# Spesifikasi gaya per kode: (gaya, [(label, warna atau [warna gradasi])])
SPEC = {
    "SKT-PLS-001": ("glossy", [("Hitam Glossy", "hitam")]),
    "SKT-PLS-002": ("doff", [("Hitam Doff", "hitam")]),
    "SKT-PLS-003": ("glossy", [("Putih", "putih"), ("Merah", "merah"), ("Biru", "biru"), ("Abu", "abu")]),
    "SKT-PLS-004": ("doff", [("Abu", "abu"), ("Army", "army"), ("Maroon", "maroon"), ("Navy", "navy")]),
    "SKT-PLS-005": ("superglossy", [("G070 Hitam Pekat", "#050506")]),
    "SKT-PLS-006": ("superglossy", [("Nardo Grey", "nardo grey"), ("Putih", "putih"), ("Kuning", "kuning")]),
    "SKT-PLS-007": ("glossy", [("Glossy", "hitam"), ("Matte", "#2a2c30:doff"), ("Lebar 126 cm", "putih")]),
    "SKT-LMB-001": ("pearl", [("Biru", ["#f4f6fb", "#9cc3ff"]), ("Ungu", ["#f4f6fb", "#c3a6ff"]),
                              ("Pink", ["#f4f6fb", "#ffb3d6"]), ("Gold", ["#f4f6fb", "#f1d08a"])]),
    "SKT-LMB-002": ("pearl", [("Ungu", ["#121218", "#5a2fa8"]), ("Biru", ["#121218", "#1f4fb8"]),
                              ("Merah", ["#121218", "#9e1f2e"])]),
    "SKT-LMB-003": ("pearl", [("Mint Green", ["#c9f2e1", "#8fd9bd", "#e6d8ff"]), ("Lilac", ["#e6d8ff", "#bfa2ea", "#cff3e6"])]),
    "SKT-LMB-004": ("pearl", [("Bunglon 3 Warna", ["#1fa8a0", "#5b3fd1", "#c22fa0"])]),
    "SKT-CRB-001": ("carbon", [("Carbon 3D Doff", "#2b2e34")]),
    "SKT-CRB-002": ("carbon_gloss", [("Carbon 5D / 6D", "#30343b")]),
    "SKT-CRB-003": ("forged", [("Forged Kevlar", "#2c3036")]),
    "SKT-CRB-004": ("carbon_gloss", [("Carbon 6D", "#30343b"), ("Forged", "#2c3036:forged")]),
    "SKT-CRM-001": ("candy", [("Merah", "merah"), ("Biru", "biru"), ("Hijau", "hijau"), ("Ungu", "ungu")]),
    "SKT-CRM-002": ("chrome", [("Gold", "gold"), ("Silver", "silver"), ("Biru", "biru")]),
    "SKT-CRM-003": ("satin", [("Red", "red"), ("Grey", "grey"), ("Blue", "blue")]),
    "SKT-CRM-004": ("superglossy", [("Super Glossy", "hitam"), ("Satin", "#5d6670:satin"), ("Lebar 152 cm", "putih")]),
    "SKT-LMP-001": ("tint", [("Hitam Smoke", "#000000:150")]),
    "SKT-LMP-002": ("tint", [("Bening Super Glossy", "#ffffff:35")]),
    "SKT-LMP-003": ("tint", [("Bunglon / Rainbow", "rainbow:120")]),
    "SKT-LMP-004": ("tint", [("Biru", "#2b6cff:120"), ("Kuning", "#ffc400:120"), ("Merah", "#ff2a3a:120")]),
    "SKT-LMP-005": ("tint", [("Bening", "#ffffff:35"), ("Smoke", "#000000:140")]),
    "SKT-PPF-001": ("clear", [("Laminating Clear", "#ffffff")]),
    "SKT-PPF-002": ("clear", [("PPF TPU Self-Healing", "#ffffff")]),
    "SKT-RFL-001": ("reflective", [("Merah", "merah"), ("Kuning", "kuning"), ("Putih", "putih"), ("Hijau", "hijau")]),
}
SCENES = {"SKU-SEI-001": "sein", "SKT-RFL-002": "lisvelg", "SKT-RFL-003": "kir"}


def font(size, bold=True):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def rgb(c):
    c = COLORS.get(c, c).lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def background():
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    t = (x * .45 + y * .55)
    a, b = np.array(rgb("#0b1221")), np.array(rgb("#14306a"))
    img = a[None, None] * (1 - t[..., None]) + b[None, None] * t[..., None]
    glow = np.exp(-(((x - .5) / .45) ** 2 + ((y - .48) / .4) ** 2))[..., None]
    img = img + glow * np.array([30, 70, 160]) * .35
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"), "RGB").convert("RGBA")


def gradient(w, h, cols, angle=35):
    cols = [np.array(rgb(c), float) for c in cols]
    yy, xx = np.mgrid[0:h, 0:w]
    a = math.radians(angle)
    t = (xx * math.cos(a) + yy * math.sin(a))
    t = (t - t.min()) / (t.max() - t.min() + 1e-9)
    n = len(cols) - 1
    idx = np.minimum((t * n).astype(int), n - 1)
    f = (t * n - idx)[..., None]
    stack = np.stack(cols)
    out = stack[idx] * (1 - f) + stack[idx + 1] * f
    return out


def finish(arr, style, rng):
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    if style in ("doff", "satin", "carbon"):
        arr = arr + rng.normal(0, 5 if style == "doff" else 3, (h, w, 1))
    if style == "satin":
        arr = arr * (0.82 + 0.3 * np.sin(yy / h * math.pi)[..., None])
    if style == "chrome":
        prof = 0.55 + 0.75 * (np.sin(yy / h * math.pi * 2.4 + 0.6) ** 2) - 0.35 * (yy / h)
        base = arr.mean(axis=(0, 1))
        arr = np.clip(base * prof[..., None] + 255 * np.clip(prof - 1.0, 0, 1)[..., None], 0, 255)
    if style == "candy":
        arr = arr * (0.45 + 0.85 * (1 - yy / h)[..., None])
        pts = rng.random((h, w)) > 0.996
        arr[pts] = 255
    if style in ("glossy", "superglossy", "pearl", "candy", "carbon_gloss", "forged", "chrome", "reflective"):
        d = (xx + yy * 0.8) / (w + h * 0.8)
        strength = {"superglossy": .55, "carbon_gloss": .4, "chrome": .25}.get(style, .3)
        band = np.exp(-((d - 0.32) / 0.07) ** 2) * strength + np.exp(-((d - 0.42) / 0.015) ** 2) * strength * .9
        arr = arr + (255 - arr) * band[..., None]
    return arr


def carbon_tex(w, h, base, forged=False, rng=None):
    b = np.array(rgb(base), float)
    if forged:
        img = Image.new("RGB", (w, h), tuple(int(v * .7) for v in b))
        d = ImageDraw.Draw(img)
        for _ in range(900):
            cx, cy = rng.integers(0, w), rng.integers(0, h)
            r = rng.integers(6, 22)
            pts = [(cx + r * math.cos(a) * rng.uniform(.4, 1.2), cy + r * math.sin(a) * rng.uniform(.4, 1.2))
                   for a in np.linspace(0, 2 * math.pi, 6, endpoint=False) + rng.uniform(0, 1)]
            s = rng.uniform(.5, 1.9)
            d.polygon(pts, fill=tuple(int(min(255, v * s)) for v in b))
        return np.array(img, float)
    yy, xx = np.mgrid[0:h, 0:w]
    cell = 14
    cx, cy = (xx // cell), (yy // cell)
    horiz = ((cx + cy) % 2 == 0)
    lx, ly = (xx % cell) / cell, (yy % cell) / cell
    shade = np.where(horiz, 0.65 + 0.7 * np.sin(ly * math.pi), 0.65 + 0.7 * np.sin(lx * math.pi))
    shade = shade * np.where(horiz, 1.0, 0.78)
    return b[None, None] * shade[..., None]


def card(label, spec, style, size, rng):
    w, h = size
    col = spec
    sub = style
    if isinstance(col, str) and ":" in col:
        col, extra = col.split(":")
        if extra in ("doff", "satin", "forged"):
            sub = extra
        elif extra.isdigit():  # bahan transparan (tint) ditampilkan sebagai lembar glossy
            sub = "glossy"
            if col == "rainbow":
                col = ["#ff3b6b", "#ffb21f", "#3be37a", "#2fa6ff", "#9b5cff"]
            elif col == "#000000":
                col = "#26282e"
    if sub in ("carbon", "carbon_gloss"):
        arr = carbon_tex(w, h, col)
    elif sub == "forged":
        arr = carbon_tex(w, h, col, forged=True, rng=rng)
    elif isinstance(col, list):
        arr = gradient(w, h, col, angle=rng.integers(20, 70))
    else:
        arr = np.ones((h, w, 3)) * np.array(rgb(col), float)
    if sub == "reflective":
        yy, xx = np.mgrid[0:h, 0:w]
        hexes = (np.abs(((xx + (yy // 16 % 2) * 8) % 16) - 8) < 1.2) | (yy % 16 < 1.2)
        arr = arr * (1 + 0.18 * hexes[..., None])
    arr = finish(arr, "carbon_gloss" if sub == "forged" else sub, rng)
    im = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB").convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), 22, fill=255)
    im.putalpha(mask)
    if not label:
        return im
    # label strip
    d = ImageDraw.Draw(im)
    f = font(22 if w > 220 else 18)
    tw = d.textlength(label, font=f)
    while tw > w - 24 and f.size > 12:
        f = font(f.size - 1)
        tw = d.textlength(label, font=f)
    d.rounded_rectangle((10, h - 48, min(w - 10, tw + 34), h - 12), 12, fill=(10, 14, 24, 200))
    d.text((22, h - 30), label, font=f, fill=(240, 244, 250), anchor="lm")
    return im


def paste_rot(bg, im, cx, cy, angle):
    shadow = Image.new("RGBA", (im.width + 60, im.height + 60), (0, 0, 0, 0))
    sh = Image.new("RGBA", im.size, (0, 0, 0, 150))
    sh.putalpha(im.getchannel("A").point(lambda v: int(v * .55)))
    shadow.paste(sh, (30, 38), sh)
    shadow = shadow.filter(ImageFilter.GaussianBlur(14)).rotate(angle, expand=True, resample=Image.BICUBIC)
    bg.alpha_composite(shadow, (int(cx - shadow.width / 2), int(cy - shadow.height / 2 + 6)))
    r = im.rotate(angle, expand=True, resample=Image.BICUBIC)
    bg.alpha_composite(r, (int(cx - r.width / 2), int(cy - r.height / 2)))


def lamp(bg, cx, cy, r):
    d = ImageDraw.Draw(bg)
    glow = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((cx - r * 1.6, cy - r * 1.6, cx + r * 1.6, cy + r * 1.6), fill=(170, 210, 255, 120))
    bg.alpha_composite(glow.filter(ImageFilter.GaussianBlur(40)))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(30, 36, 48), outline=(200, 210, 225), width=8)
    d.ellipse((cx - r * .62, cy - r * .62, cx + r * .62, cy + r * .62), fill=(235, 245, 255))
    for a in range(0, 360, 30):
        x, y = cx + r * .8 * math.cos(math.radians(a)), cy + r * .8 * math.sin(math.radians(a))
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 255, 255))


def tint_scene(bg, items, rng):
    lamp(bg, 400, 285, 150)
    n = len(items)
    w = 520 // n if n > 1 else 340
    for i, (label, spec) in enumerate(items):
        col, alpha = spec.split(":")
        alpha = int(alpha)
        hh = 380
        if col == "rainbow":
            arr = gradient(w, hh, ["#ff3b6b", "#ffb21f", "#3be37a", "#2fa6ff", "#9b5cff"], 0)
        else:
            arr = np.ones((hh, w, 3)) * np.array(rgb(col), float)
        arr = finish(arr, "glossy", rng)
        im = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).convert("RGBA")
        m = Image.new("L", (w, hh), 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, hh - 1), 18, fill=alpha)
        im.putalpha(m)
        ImageDraw.Draw(im).rounded_rectangle((0, 0, w - 1, hh - 1), 18, outline=(255, 255, 255, 140), width=3)
        x0 = 400 - (n * w + (n - 1) * 14) / 2 + i * (w + 14)
        bg.alpha_composite(im, (int(x0), 95))
        d = ImageDraw.Draw(bg)
        f = font(19)
        d.text((x0 + w / 2, 505), label, font=f, fill=(235, 242, 252), anchor="mm")


def clear_scene(bg, label, rng):
    panel = gradient(520, 320, ["#c0202c", "#7d0f18"], 60)
    panel = finish(panel, "glossy", rng)
    p = Image.fromarray(np.clip(panel, 0, 255).astype("uint8")).convert("RGBA")
    m = Image.new("L", p.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, 519, 319), 30, fill=255)
    p.putalpha(m)
    d = ImageDraw.Draw(p)
    for _ in range(14):  # goresan di area tanpa pelindung
        x, y = rng.integers(20, 200), rng.integers(30, 290)
        d.line((x, y, x + rng.integers(30, 80), y + rng.integers(-20, 20)), fill=(255, 220, 220, 150), width=2)
    bg.alpha_composite(p, (140, 130))
    film = Image.new("RGBA", (300, 340), (255, 255, 255, 38))
    fm = Image.new("L", film.size, 0)
    ImageDraw.Draw(fm).rounded_rectangle((0, 0, 299, 339), 20, fill=255)
    film.putalpha(fm.point(lambda v: int(v * .18)))
    fd = ImageDraw.Draw(film)
    fd.rounded_rectangle((0, 0, 299, 339), 20, outline=(255, 255, 255, 220), width=4)
    fd.line((40, 330, 260, 10), fill=(255, 255, 255, 110), width=26)
    paste_rot(bg, film, 470, 290, -4)
    d = ImageDraw.Draw(bg)
    d.text((240, 470), "tanpa pelindung", font=font(18, False), fill=(220, 225, 235), anchor="mm")
    d.text((470, 492), label, font=font(21), fill=(255, 255, 255), anchor="mm")


def scene(bg, kind, rng):
    d = ImageDraw.Draw(bg)
    if kind == "sein":
        for row, off in ((230, 0), (360, 6)):
            d.rounded_rectangle((110, row - 34, 690, row + 34), 30, fill=(22, 26, 34), outline=(90, 100, 118), width=4)
            for i in range(24):
                x = 140 + i * 22.5
                k = ((i + off) % 24) / 23
                c = (255, int(120 + 70 * k), 0, int(60 + 195 * k))
                glow = Image.new("RGBA", bg.size, (0, 0, 0, 0))
                ImageDraw.Draw(glow).ellipse((x - 16, row - 22, x + 16, row + 22), fill=c[:3] + (int(c[3] * .5),))
                bg.alpha_composite(glow.filter(ImageFilter.GaussianBlur(8)))
                ImageDraw.Draw(bg).rounded_rectangle((x - 7, row - 14, x + 7, row + 14), 4, fill=c)
        ImageDraw.Draw(bg).text((400, 470), "efek sein berjalan (flowing) →", font=font(24), fill=(255, 200, 90), anchor="mm")
    elif kind == "lisvelg":
        for cx, col in ((260, "merah"), (540, "kuning")):
            d.ellipse((cx - 150, 300 - 150, cx + 150, 300 + 150), fill=(18, 20, 26), outline=(60, 64, 74), width=20)
            d.ellipse((cx - 118, 182, cx + 118, 418), outline=rgb(col), width=10)
            d.ellipse((cx - 100, 200, cx + 100, 400), fill=(160, 168, 180))
            for a in range(0, 360, 72):
                d.line((cx, 300, cx + 92 * math.cos(math.radians(a)), 300 + 92 * math.sin(math.radians(a))), fill=(110, 118, 130), width=18)
            d.ellipse((cx - 24, 276, cx + 24, 324), fill=(70, 76, 86))
        d.text((400, 500), "Lis velg reflektif 4 mm / 6 mm / 8 mm", font=font(22), fill=(235, 242, 252), anchor="mm")
    elif kind == "kir":
        d.rounded_rectangle((90, 210, 710, 330), 10, fill=(240, 240, 240))
        for i in range(0, 620, 62):
            if (i // 62) % 2 == 0:
                d.rectangle((90 + i, 210, 90 + i + 62, 330), fill=(214, 30, 40))
        for i in range(0, 620, 31):
            d.line((90 + i, 210, 90 + i, 330), fill=(255, 255, 255, 60), width=1)
        for x in (180, 430, 620):
            d.polygon([(x, 150), (x + 8, 180), (x + 38, 186), (x + 8, 192), (x, 222), (x - 8, 192), (x - 38, 186), (x - 8, 180)], fill=(255, 255, 255))
        d.text((400, 400), "Reflektor merah-putih standar uji KIR", font=font(24), fill=(235, 242, 252), anchor="mm")


def swatches(bg, style, items, rng, area=(400, 280), scale=1.0):
    n = len(items)
    if n == 1:
        sizes = [(int(330 * scale), int(400 * scale))]
    else:
        cw = int(min(250, 600 / n + 40) * scale)
        sizes = [(cw, int(cw * 1.3))] * n
    spread = min(sizes[0][0] * 0.8, 680 / max(1, n)) * scale
    for i, (label, spec) in enumerate(items):
        ang = (i - (n - 1) / 2) * (9 if n > 1 else 0) + (-5 if n == 1 else 0)
        cx = area[0] + (i - (n - 1) / 2) * spread
        cy = area[1] + abs(i - (n - 1) / 2) * 12
        paste_rot(bg, card(label, spec, style, sizes[i], rng), cx, cy, -ang)


def chip(d, xy, text, fill=(30, 107, 255), size=20):
    f = font(size)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rounded_rectangle((x, y, x + tw + 28, y + size + 18), (size + 18) // 2, fill=fill)
    d.text((x + 14, y + (size + 18) / 2), text, font=f, fill=(255, 255, 255), anchor="lm")
    return tw + 28


def thumb(path, size):
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((size, size), Image.LANCZOS).convert("RGBA")
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size - 1, size - 1), 24, fill=255)
    im.putalpha(m)
    ImageDraw.Draw(im).rounded_rectangle((0, 0, size - 1, size - 1), 24, outline=(255, 255, 255, 230), width=5)
    return im


def package(bg, pkg, photos, rng):
    d = ImageDraw.Draw(bg)
    parts = [p.strip() for p in pkg["komposisi"].split("+")]
    goods = [p for p in parts if not p.upper().startswith("SRV")]
    jasa = [p for p in parts if p.upper().startswith("SRV")]
    tiles = []
    for g in goods:
        m = re.match(r"(\d+)x\s*(.+)", g)
        qty, kode = (int(m.group(1)), m.group(2)) if m else (1, g)
        bits = [b.strip().upper() for b in kode.split("/")]
        first = bits[0]
        alt = None
        if len(bits) > 1:
            alt = first.rsplit("-", 1)[0] + "-" + bits[1] if bits[1].isdigit() else (bits[1] if bits[1].startswith(("SKT", "SKU")) else "SKT-" + bits[1])
        tiles.append((qty, [k for k in (first, alt) if k]))
    n = len(tiles)
    size = {1: 340, 2: 260, 3: 200}.get(n, 170)
    gap = 56
    total = n * size + (n - 1) * gap
    x = 400 - total / 2
    y = 250 - size / 2
    for i, (qty, kodes) in enumerate(tiles):
        k = next((x for x in kodes if x in photos), kodes[0])  # utamakan varian yang punya foto asli
        if k in photos:
            im = thumb(photos[k], size)
        elif k in SPEC:
            st, items = SPEC[k]
            items = items[:1]
            if len(kodes) > 1 and kodes[1] in SPEC:
                items = [SPEC[kodes[0]][1][0], SPEC[kodes[1]][1][0]]
            sub = background().crop((0, 0, size, size))
            tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            for j, (lab, spec) in enumerate(items):
                st_j = SPEC[kodes[j]][0] if j < len(kodes) and kodes[j] in SPEC else st
                c = card("", spec, st_j, (int(size * .62), int(size * .8)), rng)
                paste_rot(tmp, c, size / 2 + (j - (len(items) - 1) / 2) * size * .3, size / 2, (j - (len(items) - 1) / 2) * -10)
            sub.alpha_composite(tmp.crop((0, 0, size, size)))
            m = Image.new("L", (size, size), 0)
            ImageDraw.Draw(m).rounded_rectangle((0, 0, size - 1, size - 1), 24, fill=255)
            sub.putalpha(m)
            ImageDraw.Draw(sub).rounded_rectangle((0, 0, size - 1, size - 1), 24, outline=(255, 255, 255, 230), width=5)
            im = sub
        else:
            im = Image.new("RGBA", (size, size), (40, 50, 70, 255))
        bg.alpha_composite(im, (int(x), int(y)))
        if qty > 1:
            chip(d, (int(x + size - 64), int(y - 16)), f"x{qty}", fill=(255, 140, 30), size=22)
        if i < n - 1:
            d.text((x + size + gap / 2, y + size / 2), "+", font=font(54), fill=(255, 255, 255), anchor="mm")
        x += size + gap
    label = "+ Jasa pasang" if pkg["lini"] == "Lampu" else "+ Jasa pasang skotlet"
    f = font(22)
    lw = d.textlength(label, font=f) + 28
    chip(d, (int(400 - lw / 2), 430), label, fill=(31, 157, 99), size=22)
    rinc = pkg["rincian"]
    f2 = font(19, False)
    while d.textlength(rinc, font=f2) > 700 and len(rinc) > 10:
        rinc = rinc[:-4] + "…"
    d.text((400, 512), rinc, font=f2, fill=(205, 216, 235), anchor="mm")


def decorate(bg, kode, tag):
    # Kode & kategori sudah tampil di kartu website; gambar hanya diberi tanda ilustrasi.
    d = ImageDraw.Draw(bg)
    d.text((W - 20, H - 18), "ILUSTRASI · FOTO ASLI MENYUSUL", font=font(13), fill=(143, 188, 255), anchor="rs")


def guess_spec(nama):
    low = nama.lower()
    found = [(c.title(), c) for c in COLORS if re.search(r"\b" + re.escape(c) + r"\b", low)] or [("Hitam", "hitam")]
    style = ("doff" if "doff" in low or "matte" in low else "chrome" if "chrome" in low else
             "carbon" if "carbon" in low else "pearl" if "lembayung" in low else "glossy")
    return style, found[:4]


def main(all_items=False):
    os.makedirs(OUT, exist_ok=True)
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    photos = {r["kode"].upper(): os.path.join(BASE, "static", r["photo"])
              for r in c.execute("SELECT kode,photo FROM products WHERE photo!='' AND photo IS NOT NULL")
              if os.path.isfile(os.path.join(BASE, "static", r["photo"]))}
    cond = "" if all_items else " WHERE photo='' OR photo IS NULL"
    products = c.execute("SELECT * FROM products" + cond).fetchall()
    packages = c.execute("SELECT * FROM packages" + cond).fetchall()
    done = 0
    for p in products:
        rng = np.random.default_rng(zlib.crc32(p["kode"].encode()))
        bg = background()
        kode = p["kode"].upper()
        if kode in SCENES:
            scene(bg, SCENES[kode], rng)
        elif p["lini"] == "Skotlet" or kode in SPEC:
            style, items = SPEC.get(kode) or guess_spec(p["nama"])
            if style == "tint":
                tint_scene(bg, items, rng)
            elif style == "clear":
                clear_scene(bg, items[0][0], rng)
            else:
                swatches(bg, style, items, rng)
        else:
            continue  # produk lampu tanpa aturan: tetap pakai ilustrasi kategori
        decorate(bg, kode, p["spesifikasi"] if p["lini"] == "Skotlet" else p["kendaraan"])
        bg.convert("RGB").save(os.path.join(OUT, kode + ".jpg"), "JPEG", quality=86, optimize=True)
        done += 1
    for k in packages:
        rng = np.random.default_rng(zlib.crc32(k["kode"].encode()))
        bg = background()
        package(bg, k, photos, rng)
        decorate(bg, k["kode"].upper(), f"Paket {k['lini']} · {k['kendaraan']}")
        bg.convert("RGB").save(os.path.join(OUT, k["kode"].upper() + ".jpg"), "JPEG", quality=86, optimize=True)
        done += 1
    c.close()
    print(f"{done} gambar ilustrasi dibuat di {OUT}")


if __name__ == "__main__":
    random.seed(42)
    main(all_items="--semua" in sys.argv)
