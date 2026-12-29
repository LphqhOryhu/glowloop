# Génère le kit visuel : python make_kit.py <dossier_sortie> [NOM]
# Dépendance : pip install pillow  (police Inter ExtraBold/SemiBold, à adapter si absente)
import math, colorsys, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops
OUT = sys.argv[1]
FONT = "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf"
FONT_M = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)

def hsv(h, s=0.72, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1, s, v); return (int(r*255), int(g*255), int(b*255))

def bg(w, h, cx=None, cy=None):
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for y in range(h):
        k = y / (h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOT)))
    return im

def glow_add(base, layer, radii=((40, 0.9), (14, 1.0), (4, 1.0))):
    out = base
    for r, gain in radii:
        bl = layer.filter(ImageFilter.GaussianBlur(r))
        if gain != 1.0:
            bl = bl.point(lambda v: min(255, int(v * gain)))
        out = ImageChops.add(out, bl)
    return ImageChops.add(out, layer)

def rings(size, cx, cy, radii, thick, gap_deg, rot0, hue0=0.0, hue_step=0.07, ball=None, ss=1):
    layer = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i, r in enumerate(radii):
        col = hsv(hue0 + i * hue_step)
        start = rot0 + i * 23 + gap_deg / 2
        end = rot0 + i * 23 + 360 - gap_deg / 2
        d.arc([cx - r, cy - r, cx + r, cy + r], start, end, fill=col, width=int(thick))
    if ball:
        bx, by, br = ball
        # traînée
        for k in range(10, 0, -1):
            a = 1 - k / 11
            tx, ty = bx - k * br * 0.55, by + k * br * 0.55
            c = tuple(int(v * a * 0.8) for v in hsv(0.88, 0.45))
            d.ellipse([tx - br * a, ty - br * a, tx + br * a, ty + br * a], fill=c)
        d.ellipse([bx - br, by - br, bx + br, by + br], fill=(255, 255, 255))
    return layer

S = 3  # suréchantillonnage
# ---------------- logo 1080x1080 (photo de profil)
N = 1080 * S
c = N // 2
im = bg(N, N)
radii = [N * 0.13 + i * N * 0.058 for i in range(6)]
lay = rings((N, N), c, c, radii, N * 0.024, 58, rot0=-60, hue0=0.0, hue_step=1/6.5,
            ball=(c + N * 0.0, c - N * 0.0, N * 0.045))
im = glow_add(im, lay, ((N*0.035, 0.9), (N*0.012, 1.0), (N*0.004, 1.0)))
im = im.resize((1080, 1080), Image.LANCZOS)
im.save(f"{OUT}/logo_1080.png")
# aperçu rond
mask = Image.new("L", (1080, 1080), 0); ImageDraw.Draw(mask).ellipse([0, 0, 1079, 1079], fill=255)
prev = Image.new("RGB", (1080, 1080), (255, 255, 255)); prev.paste(im, (0, 0), mask)
prev.resize((320, 320), Image.LANCZOS).save(f"{OUT}/logo_preview_round.png")

# ---------------- bannière YouTube 2560x1440 (zone sûre 1546x423 au centre)
BW, BH = 2560 * 2, 1440 * 2
s = 2
ban = bg(BW, BH)
lay = Image.new("RGB", (BW, BH))
for side, cx, hue0, rot in ((-1, BW * 0.12, 0.0, 200), (1, BW * 0.88, 0.5, 20)):
    rr = [BH * 0.06 + i * BH * 0.035 for i in range(14)]
    l = rings((BW, BH), cx, BH / 2, rr, BH * 0.008, 50, rot0=rot, hue0=hue0, hue_step=0.065)
    lay = ImageChops.add(lay, l)
fade = Image.new("L", (BW, BH))
fd = ImageDraw.Draw(fade)
for x in range(BW):
    k = abs(x - BW / 2) / (BW / 2)
    v = 0.0 if k < 0.42 else min(1.0, (k - 0.42) / 0.25)
    fd.line([(x, 0), (x, BH)], fill=int(255 * v))
lay = Image.composite(lay, Image.new("RGB", (BW, BH)), fade)
dl = ImageDraw.Draw(lay)
# balles lumineuses
for bx, by, br in ((BW * 0.12, BH * 0.5, BH * 0.014), (BW * 0.88, BH * 0.5, BH * 0.014)):
    dl.ellipse([bx - br, by - br, bx + br, by + br], fill=(255, 255, 255))
ban = glow_add(ban, lay, ((60, 0.9), (20, 1.0), (6, 1.0)))
# titre
f = ImageFont.truetype(FONT, int(170 * s))
txt = (sys.argv[2] if len(sys.argv) > 2 else "GLOWLOOP").upper()
tl = Image.new("RGB", (BW, BH))
td = ImageDraw.Draw(tl)
bb = td.textbbox((0, 0), txt, font=f)
tw, th = bb[2] - bb[0], bb[3] - bb[1]
tx, ty = (BW - tw) / 2 - bb[0], BH / 2 - th / 2 - bb[1] - 45 * s
# dégradé arc-en-ciel dans le texte
tm = Image.new("L", (BW, BH), 0)
ImageDraw.Draw(tm).text((tx, ty), txt, font=f, fill=255)
grad = Image.new("RGB", (BW, BH))
gd = ImageDraw.Draw(grad)
x0, x1 = int(tx + bb[0]), int(tx + bb[0] + tw)
for x in range(x0, x1 + 1):
    gd.line([(x, 0), (x, BH)], fill=hsv(0.83 - (x - x0) / max(1, x1 - x0) * 0.83, 0.62))
tl.paste(grad, (0, 0), tm)
ban = glow_add(ban, tl, ((50, 0.7), (14, 0.5)))
white = Image.new("RGB", (BW, BH), (255, 255, 255))
core = tm.point(lambda v: int(v * 0.12))
ban.paste(white, (0, 0), core)
f2 = ImageFont.truetype(FONT_M, int(52 * s))
sub = "satisfying physics  •  new video every day"
d = ImageDraw.Draw(ban)
bb2 = d.textbbox((0, 0), sub, font=f2)
d.text(((BW - (bb2[2] - bb2[0])) / 2 - bb2[0], ty + bb[3] + 40 * s), sub, font=f2, fill=(205, 200, 230))
ban = ban.resize((2560, 1440), Image.LANCZOS)
ban.save(f"{OUT}/youtube_banner_2560x1440.png")
# aperçu avec zone sûre
p = ban.copy(); dp = ImageDraw.Draw(p)
dp.rectangle([(2560 - 1546) / 2, (1440 - 423) / 2, (2560 + 1546) / 2, (1440 + 423) / 2], outline=(255, 255, 0), width=4)
p.resize((1280, 720), Image.LANCZOS).save(f"{OUT}/banner_safe_zone_preview.png")
