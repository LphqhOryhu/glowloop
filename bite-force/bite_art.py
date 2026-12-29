"""Dessins vectoriels (têtes d'animaux et objets) pour bite_force.py. Tout est dessiné en code."""
import math
import random

import skia

# Repère d'une tête : charnière de la mâchoire en (0, 0), museau vers +x, y vers le bas.
OX, OY, IW, IH = 620, 620, 1500, 1200         # origine et taille des calques


def C(h, a=255):
    h = h.lstrip("#")
    return skia.Color(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def P(color, stroke=0, blur=0, add=False):
    p = skia.Paint(AntiAlias=True, Color=C(color) if isinstance(color, str) else color)
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if add:
        p.setBlendMode(skia.BlendMode.kPlus)
    return p


def spline(pts, closed=True, k=0.5):
    """Courbe lisse passant par les points. Un point (x, y, 1) est un angle vif."""
    n = len(pts)
    path = skia.Path()
    path.moveTo(pts[0][0], pts[0][1])
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        p0 = pts[i - 1] if closed or i else a
        p3 = pts[(i + 2) % n] if closed or i + 2 < n else b
        ta = (0, 0) if len(a) > 2 else ((b[0] - p0[0]) * k / 2, (b[1] - p0[1]) * k / 2)
        tb = (0, 0) if len(b) > 2 else ((p3[0] - a[0]) * k / 2, (p3[1] - a[1]) * k / 2)
        s = 2 / 3
        path.cubicTo(a[0] + ta[0] * s * 1.0, a[1] + ta[1] * s, b[0] - tb[0] * s, b[1] - tb[1] * s, b[0], b[1])
    if closed:
        path.close()
    return path


def grad(p, y0, y1, *cols):
    p.setShader(skia.GradientShader.MakeLinear([(0, y0), (0, y1)], [C(c) for c in cols]))
    return p


FADE = [0]                                    # rayon où le liseré s'efface autour de la charnière


def mixc(a, b, u):
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join(f"{int(int(a[k:k + 2], 16) * (1 - u) + int(b[k:k + 2], 16) * u):02x}" for k in (0, 2, 4))


def solid(c, path, cols, rim, y=None, rim_w=5, shade=0.55):
    """Volume : dégradé, ombre teintée en bas, lumière en haut, liseré néon."""
    b = path.getBounds()
    y0, y1 = y or (b.top(), b.bottom())
    dark = C(mixc(cols[-1], "#1a0618", 0.62), int(255 * min(1, shade * 1.25)))
    big = min(1.0, min(b.width(), b.height()) / 170)
    c.drawPath(path, grad(P("#ffffff"), y0, y1, *cols))
    c.save()
    c.clipPath(path, skia.ClipOp.kIntersect, True)
    c.save()
    c.translate(-8 * big, -20 * big)
    c.drawPath(path, P(dark, 44 * big, 24 * big))
    c.restore()
    c.save()
    c.translate(4, 15 * big)
    c.drawPath(path, P(C(mixc(cols[0], "#ffffff", 0.65), 120), 18 * big, 11 * big))
    c.restore()
    c.restore()
    p = P(rim, rim_w)
    if FADE[0]:
        p.setShader(skia.GradientShader.MakeRadial((-70, 20), FADE[0], [C(rim, 0), C(rim, 0), C(rim)], [0, 0.55, 1]))
    c.drawPath(path, p)


def tooth(c, x, y, w, h, up=False, curve=0.0, blunt=False, col=("#ffffff", "#d9cfae")):
    s = -1 if up else 1
    p = skia.Path()
    p.moveTo(x - w / 2, y - s * 6)
    if blunt:
        p.lineTo(x - w * 0.46, y + s * h * 0.8)
        p.quadTo(x - w * 0.4, y + s * h, x, y + s * h)
        p.quadTo(x + w * 0.4, y + s * h, x + w * 0.46, y + s * h * 0.8)
    else:
        p.quadTo(x - w * 0.42 + curve * 0.2, y + s * h * 0.6, x + curve, y + s * h)
        p.quadTo(x + w * 0.5 + curve * 0.4, y + s * h * 0.5, x + w / 2, y - s * 6)
    p.lineTo(x + w / 2, y - s * 6)
    p.close()
    a, b = (y + s * h, y) if up else (y, y + s * h)
    c.drawPath(p, grad(P("#ffffff"), y + s * h, y, *col))
    c.drawPath(p, P(skia.Color(40, 25, 30, 170), 2.5))


def ell(c, x, y, rx, ry, paint):
    c.drawOval(skia.Rect.MakeLTRB(x - rx, y - ry, x + rx, y + ry), paint)


def spots(c, path, pts, col):
    c.save()
    c.clipPath(path, skia.ClipOp.kIntersect, True)
    for x, y, r in pts:
        ell(c, x, y, r * 1.15, r * 0.85, P(col, blur=2))
    c.restore()


def clipped(c, path, fn):
    c.save()
    c.clipPath(path, skia.ClipOp.kIntersect, True)
    fn()
    c.restore()


def mane(seed, cx, cy, r0, r1, n, a0, a1):
    rng = random.Random(seed)
    pts = []
    for i in range(n * 2 + 1):
        a = math.radians(a0 + (a1 - a0) * i / (n * 2))
        r = (r1 * rng.uniform(0.9, 1.08) if i % 2 else r0)
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r) + (() if i % 2 == 0 else (1,)))
    return spline(pts)


# ------------------------------------------------------------------ têtes
# Chaque animal : neck(c), lower(c), upper(c) + dict de réglages (voir ANIMALS).
SKIN, SKIN2, HAIR, HAIR2 = "#f6bd92", "#d98e63", "#5a3220", "#2c150c"


def skin(c, path):
    c.drawPath(path, P(SKIN))


def soft(c, path, col, a, blur, clip=None):
    c.save()
    if clip is not None:
        c.clipPath(clip, skia.ClipOp.kIntersect, True)
    c.drawPath(path, P(C(col, a), blur=blur))
    c.restore()


def strands(c, clip, lines, col, a, w):
    c.save()
    c.clipPath(clip, skia.ClipOp.kIntersect, True)
    for ln in lines:
        c.drawPath(spline(ln, False), P(C(col, a), w))
    c.restore()


def human_neck(c):
    n = spline([(-150, -60), (60, 30), (74, 130), (66, 230), (84, 330), (200, 420), (-420, 420), (-250, 330), (-176, 220), (-160, 90)])
    skin(c, n)
    soft(c, spline([(-90, 60), (110, 70), (130, 150), (60, 210), (-60, 170)]), "#a8583a", 190, 24, n)
    soft(c, spline([(-190, 0), (-130, 40), (-130, 240), (-260, 360), (-330, 330)]), "#b9683f", 170, 22, n)
    c.drawPath(spline([(20, 170), (36, 260), (74, 330)], False), P(C("#c67a50", 170), 7, 3))
    c.drawPath(spline([(72, 130), (66, 230), (84, 330)], False), P("#ffd9b8", 5))
    t = spline([(-236, 316, 1), (-120, 352), (0, 366), (112, 340, 1), (230, 392), (320, 470), (380, 720, 1), (-700, 720, 1), (-640, 520), (-420, 380)])
    solid(c, t, ("#3a86ff", "#1a3fa8"), "#8fc0ff")
    c.drawPath(spline([(-236, 318), (-120, 356), (0, 370), (112, 342)], False), P("#1f56c8", 17))


def human_lower(c):
    for k in range(5):
        x = 112 + k * 21
        tooth(c, x, 16 - k * 1.2, 21, 25, True, blunt=True, col=("#ffffff", "#e6e2dc"))
    j = spline([(-60, -40), (30, 4), (110, 22), (186, 12), (212, 6), (226, 20), (214, 38), (208, 52), (226, 80), (218, 116), (176, 142),
                (96, 138), (10, 112), (-56, 66), (-84, 10)])
    skin(c, j)
    c.drawPath(spline([(168, 16), (206, 4), (228, 19), (212, 37), (178, 34)]), P("#d8706c"))
    c.drawPath(spline([(186, 15), (208, 11), (220, 18)], False), P(C("#ffb9b0", 200), 5, 2))
    b = spline([(-90, -46), (0, -40), (48, -6), (66, 40), (112, 60), (160, 46), (204, 47), (214, 60), (238, 84), (232, 128), (184, 162),
                (96, 160), (4, 130), (-66, 80), (-98, 16)])
    c.drawPath(b, grad(P("#ffffff"), -40, 160, "#6b3d27", HAIR2))
    rng = random.Random(4)
    ln = []
    for _ in range(150):
        x, y = rng.uniform(-90, 225), rng.uniform(-30, 150)
        ln.append([(x, y), (x + 5, y + 9), (x + 14, y + 17)])
    strands(c, b, ln, "#a9683f", 105, 3)
    c.drawPath(spline([(214, 60), (238, 84), (232, 128), (184, 162), (96, 160), (4, 130), (-50, 92)], False), P("#c98a5c", 5))


def human_upper(c):
    for k in range(5):
        x = 112 + k * 21
        tooth(c, x, 0, 21, 28, blunt=True, col=("#ffffff", "#ece8e2"))
    h = spline([(-84, 40), (-150, 10), (-196, -110), (-160, -270), (-20, -345), (110, -330), (172, -270), (188, -214), (184, -180), (204, -146),
                (240, -104), (246, -84), (228, -68), (206, -62), (204, -42), (222, -22), (216, -4), (180, 4), (104, 6), (40, 16), (-10, 36)])
    skin(c, h)
    # lumières et ombres du visage
    soft(c, spline([(-90, 50), (120, 14), (110, -20), (30, -36), (-60, -60)]), "#d07f55", 150, 24, h)
    soft(c, spline([(90, -200), (170, -205), (184, -180), (160, -128), (110, -136)]), "#cf8259", 130, 15, h)
    soft(c, spline([(196, -72), (238, -76), (226, -52), (200, -46)]), "#b9633f", 170, 8, h)
    soft(c, skia.Path().addOval(skia.Rect.MakeLTRB(42, -112, 142, -48)), "#ff7f6b", 105, 18, h)
    soft(c, skia.Path().addOval(skia.Rect.MakeLTRB(100, -290, 176, -226)), "#ffe6cc", 170, 16, h)
    soft(c, spline([(200, -150), (222, -122), (236, -104), (224, -100), (204, -124)]), "#fff0dd", 190, 6, h)
    c.drawPath(spline([(206, -76), (200, -90), (210, -104)], False), P(C("#b4623e", 220), 6))
    ell(c, 222, -72, 9, 5, P("#8a3f28"))
    # bouche et moustache
    c.drawPath(spline([(170, -8), (204, -26), (224, -19), (214, 0), (176, 5)]), P("#d8706c"))
    m = spline([(212, -46), (222, -34), (206, -22), (166, -6), (126, 14), (118, -4), (152, -36), (190, -52)])
    c.drawPath(m, grad(P("#ffffff"), -52, 14, "#6b3d27", HAIR2))
    strands(c, m, [[(200 - k * 9, -50 + k * 3), (190 - k * 9, -30 + k * 3), (172 - k * 9, -8 + k * 3)] for k in range(9)], "#a9683f", 130, 3)
    # contour du profil
    c.drawPath(spline([(172, -270), (188, -214), (184, -180), (204, -146), (240, -104), (246, -84), (228, -68), (206, -62), (208, -48)], False),
               P("#ffe0c2", 5))
    # cheveux : côtés courts, dessus long coiffé vers l'arrière
    side = spline([(120, -286), (84, -236), (46, -214), (34, -160), (26, -96), (4, -60), (-22, -130), (-64, -128), (-78, -60), (-92, -20),
                   (-92, 40), (-150, 26), (-204, -100), (-180, -260), (-40, -350), (100, -340)])
    c.drawPath(side, grad(P("#ffffff"), -320, 40, "#4a2a1b", "#7a4c33"))
    rng = random.Random(2)
    strands(c, side, [[(x, y), (x - 9, y + 14), (x - 15, y + 30)] for x, y in ((rng.uniform(-200, 90), rng.uniform(-330, 20)) for _ in range(170))],
            "#23100a", 90, 3)
    # favoris qui rejoignent la barbe
    fav = spline([(28, -120), (34, -60), (40, -10), (58, 40), (10, 50), (-40, 30), (-92, 40), (-90, -30), (-60, -56), (-10, -66)])
    c.save()
    c.clipPath(h, skia.ClipOp.kIntersect, True)
    c.drawPath(fav, grad(P("#ffffff"), -110, 50, "#7a4c33", "#54301f"))
    c.restore()
    strands(c, fav, [[(x, y), (x + 3, y + 12), (x + 9, y + 23)] for x, y in ((rng.uniform(-90, 50), rng.uniform(-110, 25)) for _ in range(60))],
            "#2c150c", 110, 3)
    top = spline([(158, -262, 1), (206, -300), (222, -356), (186, -398), (110, -420), (-10, -424), (-130, -384), (-206, -290), (-222, -190),
                  (-190, -170), (-130, -236), (-40, -272), (60, -276), (110, -262)])
    c.drawPath(top, grad(P("#ffffff"), -424, -180, "#8a5232", HAIR, HAIR2))
    ln = []
    for k in range(17):
        u = k / 16
        ln.append([(150 + 62 * u, -264 - 86 * u), (120 + 20 * u, -292 - 104 * u), (0, -286 - 128 * u), (-120 - 10 * u, -238 - 140 * u),
                   (-196 - 22 * u, -176 - 80 * u)])
    strands(c, top, ln[::2], "#d79a63", 85, 5)
    strands(c, top, ln[1::2], "#1d0c06", 70, 5)
    c.drawPath(spline([(158, -262, 1), (206, -300), (222, -356), (186, -398), (110, -420), (-10, -424), (-130, -384), (-206, -290), (-222, -190)], False),
               P("#e0a26c", 5))
    # oreille
    e = spline([(-58, -110), (-50, -152), (-16, -164), (12, -140), (8, -100), (-14, -76), (-22, -48), (-42, -44), (-52, -70)])
    soft(c, e, "#7a3a22", 150, 9)
    skin(c, e)
    soft(c, spline([(-40, -120), (-16, -144), (0, -122), (-14, -90), (-34, -76)]), "#b4623e", 190, 6, e)
    c.drawPath(spline([(-42, -112), (-34, -142), (-10, -148), (2, -128)], False), P("#ffdcbc", 5))
    c.drawPath(e, P("#d28a60", 3))


def human_cheek(c, a, up, low):
    """Joue : peau tendue entre les deux mâchoires, avec la commissure des lèvres."""
    def at(x, y, deg):
        t = math.radians(deg)
        return (x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t))
    u1, l1 = at(126, 2, -up), at(126, 22, low)
    mid = at(74, 12, (low - up) / 2)
    p = spline([at(30, -30, -up), at(60, -14, -up), u1 + (1,), at(96, 6, -up * 0.8), mid, at(96, 18, low * 0.8), l1 + (1,), at(110, 60, low),
                at(64, 62, low), at(34, 30, low)])
    skin(c, p)
    soft(c, spline([at(20, 0, 0), at(70, -20, -up * 0.5), mid, at(70, 50, low * 0.6), at(40, 60, low)]), "#c9764c", 130, 16, p)
    c.drawPath(spline([u1, at(96, 6, -up * 0.8), mid, at(96, 18, low * 0.8), l1], False), P("#c9645c", 9))


def human_eye(c, mood, look, blink, strain):
    x, y = 132, -172
    br = -strain * 15
    if mood == 2:
        for d in (-1, 1):
            c.drawLine(x - 22, y - 20 * d, x + 24, y + 20 * d, P("#5b2a1a", 12))
        brow = [(74, -226), (116, -252), (170, -240)]
    else:
        op = (1 - blink) * (0.62 if mood == 1 else 1.0)
        e = spline([(x - 34, y + 4, 1), (x - 8, y - 27 * op), (x + 24, y - 22 * op), (x + 37, y - 4 * op), (x + 24, y + 19 * op), (x - 6, y + 19 * op)])
        c.drawPath(e, P("#ffffff"))
        c.save()
        c.clipPath(e, skia.ClipOp.kIntersect, True)
        ix, iy = x + 13 + look, y - 2
        ell(c, ix, iy, 18, 21, P("#1d5fae"))
        ell(c, ix, iy + 3, 14, 16, P("#4fb3ff"))
        ell(c, ix + 1, iy, 8.5, 10, P("#0b0a12"))
        c.drawPath(spline([(x - 40, y - 34), (x + 45, y - 34), (x + 40, y - 14 * op), (x - 34, y - 6)]), P(C("#6a3550", 80), blur=4))
        ell(c, ix + 6, iy - 8 * op, 5.5, 5.5, P("#ffffff"))
        ell(c, ix - 6, iy + 8 * op, 2.6, 2.6, P("#dff2ff"))
        c.restore()
        c.drawPath(spline([(x - 38, y + 5), (x - 8, y - 28 * op), (x + 25, y - 23 * op), (x + 40, y - 5 * op)], False), P("#3a1a10", 8))
        c.drawPath(spline([(x - 4, y + 20 * op), (x + 24, y + 19 * op)], False), P(C("#a85c3c", 200), 3.5))
        c.drawPath(spline([(x - 30, y - 12 * op - 8), (x - 4, y - 28 * op - 12), (x + 26, y - 23 * op - 10)], False), P(C("#b9683f", 190), 4))
        brow = [(72, -222 - br * 0.3), (116, -246 - br * 0.9), (178, -226 - br * 1.3)]
    c.drawPath(spline(brow, False), P("#3b1d11", 19))
    c.drawPath(spline([(p[0], p[1] - 4) for p in brow], False), P(C("#8a5232", 190), 6))


def locks(c, seed, cx, cy, rings, a0, a1, lean=0.35):
    """Crinière : mèches effilées, de l'extérieur (sombre) vers l'intérieur (clair)."""
    rng = random.Random(seed)
    for r, ln, w, n, ca, cb in rings:
        order = list(range(n))
        rng.shuffle(order)
        for i in order:
            a = math.radians(a0 + (a1 - a0) * (i + rng.uniform(-0.3, 0.3)) / (n - 1))
            L, b = ln * rng.uniform(0.8, 1.15), a + lean * rng.uniform(0.6, 1.4)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            nx, ny = -math.sin(a), math.cos(a)
            mx, my = x + math.cos(a) * L * 0.55, y + math.sin(a) * L * 0.55
            tx, ty = x + math.cos(b) * L, y + math.sin(b) * L
            p = spline([(x - math.cos(a) * 30, y - math.sin(a) * 30), (x + nx * w * 0.5, y + ny * w * 0.5), (mx + nx * w * 0.42, my + ny * w * 0.42),
                        (tx, ty, 1), (mx - nx * w * 0.34, my - ny * w * 0.34), (x - nx * w * 0.5, y - ny * w * 0.5)])
            pt = P("#ffffff")
            pt.setShader(skia.GradientShader.MakeLinear([(x, y), (tx, ty)], [C(mixc(ca, "#000000", rng.uniform(0, 0.18))), C(cb)]))
            c.drawPath(p, pt)
            c.drawPath(spline([(x, y), (mx, my), (tx, ty)], False), P(C(mixc(cb, "#ffffff", 0.35), 70), 3))


def lion_neck(c):
    ell(c, -130, 60, 380, 420, P("#5b2208"))
    locks(c, 5, -130, 40, ((380, 150, 95, 30, "#4a1a06", "#8a3a10"), (300, 150, 95, 26, "#6b2a0a", "#a84d17"), (215, 150, 95, 22, "#8a3a10", "#c9651f")), 20, 340)


def lion_lower(c):
    j = spline([(-60, 20), (60, 22), (240, 14), (396, 6), (430, 26), (424, 78), (372, 108), (220, 116), (60, 130), (-60, 100)])
    for x, h, w in ((388, 74, 36), (354, 22, 18), (250, 34, 42), (206, 38, 46), (158, 32, 44)):
        tooth(c, x, 14, w, h, True, curve=-6 if h > 60 else 0)
    solid(c, j, ("#f3c581", "#cf9145"), "#ffdd9a")
    soft(c, spline([(320, 10), (440, 0), (450, 100), (350, 130), (290, 70)]), "#fff3da", 235, 14, j)
    for dx, w, L in ((-52, 34, 44), (-26, 40, 66), (6, 38, 52)):      # barbiche
        x = 372 + dx
        c.drawPath(spline([(x + w * 0.6, 84), (x + w * 0.45, 112), (x - 8, 100 + L, 1), (x - w * 0.5, 116), (x - w * 0.6, 88)]),
                   grad(P("#ffffff"), 84, 100 + L, "#fff3da", "#dcb47a"))
    c.drawPath(spline([(180, 20), (300, 16), (404, 10)], False), P("#5a2a22", 8))


def lion_upper(c):
    locks(c, 9, -20, -90, ((250, 150, 92, 21, "#6b2a0a", "#a84d17"), (196, 140, 88, 19, "#9a4413", "#d9772c"), (140, 120, 78, 17, "#c2601c", "#f0a04a")), 100, 302, 0.25)
    for x, h, w in ((400, 92, 42), (440, 26, 18), (330, 24, 30), (276, 44, 50), (222, 46, 52), (168, 34, 46)):
        tooth(c, x, -6, w, h, curve=-10 if h > 60 else 0)
    ear = spline([(-62, -236), (-78, -318), (-28, -366), (34, -346), (58, -280), (40, -222)])
    solid(c, ear, ("#e8b265", "#a86a28"), "#ffdd9a")
    c.drawPath(spline([(-40, -240), (-46, -304), (-16, -334), (22, -314), (34, -262), (20, -232)]), P("#6b3218", blur=4))
    for k in range(4):
        c.drawPath(spline([(-34 + k * 14, -226), (-30 + k * 16, -270), (-10 + k * 13, -306 + k * 7, 1), (-14 + k * 16, -256), (-18 + k * 14, -226)]), P("#f3cf96"))
    h = spline([(-50, 60), (-112, -50), (-86, -200), (10, -268), (110, -272), (190, -238), (250, -200), (350, -188), (440, -176), (478, -140),
                (474, -52), (436, 4), (300, 12), (180, 4), (60, 26)])
    solid(c, h, ("#f8cd86", "#dba254"), "#ffe2a6")
    soft(c, spline([(170, -236), (260, -196), (430, -176), (430, -150), (280, -160), (190, -190)]), "#ffe9bf", 170, 12, h)
    soft(c, spline([(300, -104), (410, -122), (482, -108), (478, -30), (430, 12), (310, 14), (256, -40)]), "#fff3da", 255, 10, h)
    soft(c, spline([(60, -110), (150, -96), (200, -60), (120, -10), (20, -30)]), "#fbe3b4", 170, 22, h)
    soft(c, spline([(226, -196), (270, -150), (300, -96), (270, -92), (228, -140)]), "#a8652a", 130, 12, h)
    n = spline([(408, -188), (468, -184), (498, -150), (482, -118), (452, -110), (428, -136)])
    solid(c, n, ("#a8574e", "#5c2423"), "#e08a7c", rim_w=3)
    ell(c, 478, -134, 9, 6, P("#260b0c"))
    c.drawPath(spline([(456, -112), (450, -70), (410, -28), (340, -14)], False), P(C("#6b3218", 220), 7))
    for x, y in ((330, -62), (362, -76), (352, -42), (392, -54), (318, -34)):
        ell(c, x, y, 5, 5, P("#8a5226"))
    for y in (-60, -74, -42):
        c.drawPath(spline([(356, y), (270, y + 4), (176, y + 40)], False), P(C("#ffffff", 210), 3))
    # contour sombre de l'oeil et larmier
    c.drawPath(spline([(142, -186), (170, -220), (212, -214), (232, -180), (262, -138, 1), (214, -146), (168, -146)]), P("#4a2212", blur=2))
    for k, (x, y) in enumerate(((60, -236), (92, -246), (76, -214), (108, -226))):
        ell(c, x, y, 7, 4, P(C("#b9783a", 200)))


def hyena_neck(c):
    n = spline([(20, 120), (-60, 260), (-120, 700), (-700, 700), (-700, -260), (-400, -300), (-200, -240), (-60, -200)])
    mo = mane(2, -330, 80, 330, 440, 12, 215, 300)
    solid(c, mo, ("#4a3524", "#1e140d"), "#9c7a50")
    solid(c, n, ("#c2a071", "#7d6243"), "#e8cfa0")
    rng = random.Random(4)
    spots(c, n, [(rng.uniform(-600, 0), rng.uniform(-180, 560), rng.uniform(18, 36)) for _ in range(44)], "#3b2a1c")


def hyena_lower(c):
    j = spline([(-50, 20), (60, 20), (240, 12), (420, 2), (456, 24), (440, 74), (350, 100), (200, 106), (30, 130), (-60, 80)])
    for x, h, w in ((410, 62, 34), (330, 34, 40), (280, 46, 50), (226, 50, 54), (166, 40, 50)):
        tooth(c, x, 12, w, h, True)
    solid(c, j, ("#6d5238", "#3d2c1d"), "#c6a273")


def hyena_upper(c):
    for ex, sh in ((-66, 0.6), (0, 1)):
        ear = spline([(ex - 40, -200), (ex - 72, -320), (ex - 14, -384), (ex + 52, -330), (ex + 50, -210)])
        solid(c, ear, ("#a88557", "#5e462c") if sh == 1 else ("#6d5538", "#3d2c1d"), "#e0c08c")
    ell(c, -8, -300, 28, 48, P("#2b1c14", blur=6))
    for x, h, w in ((414, 72, 38), (450, 24, 18), (340, 40, 44), (286, 54, 56), (228, 56, 58), (166, 38, 50)):
        tooth(c, x, -4, w, h)
    h = spline([(-40, 70), (-120, -40), (-104, -190), (20, -246), (140, -226), (230, -168), (360, -146), (452, -146), (490, -110),
                (478, -36), (440, 6), (300, 12), (180, 6), (60, 26)])
    solid(c, h, ("#d0ad7a", "#94754c"), "#f0d6a6")
    clipped(c, h, lambda: c.drawPath(spline([(300, -200), (520, -200), (520, 40), (260, 40), (300, -40)]), P("#2c1e16", blur=22)))
    c.drawPath(spline([(436, -158), (478, -150), (500, -116), (478, -88), (440, -108)]), P("#0f0a0a"))
    spots(c, h, [(-50, -40, 24), (-60, -120, 20), (10, -60, 22), (60, -30, 16), (0, -190, 17), (70, -100, 15), (-20, 20, 18)], "#4a3524")


def hippo_neck(c):
    solid(c, spline([(40, 140), (-40, 330), (-60, 700), (-700, 700), (-700, -330), (-420, -330), (-160, -270), (0, -180)]),
          ("#8b7a94", "#4c3f58"), "#c9b3d6")
    for k in range(3):
        c.drawPath(spline([(-170 - k * 70, -200), (-140 - k * 80, 40), (-190 - k * 80, 300)], False), P(skia.Color(40, 25, 50, 110), 10, 4))


def hippo_lower(c):
    for x, h, w in ((470, 118, 50), (536, 46, 30), (330, 32, 46), (270, 34, 48), (208, 34, 48), (150, 30, 44)):
        tooth(c, x, 16, w, h, True, curve=-14 if h > 100 else 0, blunt=h < 100, col=("#fff6d8", "#d8bd7c"))
    j = spline([(-70, 20), (60, 30), (240, 26), (420, 10), (560, 0), (606, 50), (586, 140), (480, 186), (300, 170), (120, 186), (-40, 160)])
    solid(c, j, ("#d79aa5", "#84606f"), "#f7c3cc")


def hippo_upper(c):
    for x, h, w in ((500, 62, 44), (440, 44, 36), (330, 30, 46), (270, 32, 48), (208, 32, 48), (150, 30, 44)):
        tooth(c, x, -8, w, h, blunt=True, col=("#fff6d8", "#d8bd7c"))
    ear = spline([(-90, -190), (-118, -278), (-72, -310), (-30, -262), (-34, -190)])
    solid(c, ear, ("#93809c", "#594a66"), "#d5bfe2")
    ell(c, -74, -250, 18, 26, P("#e59aa8", blur=5))
    h = spline([(-60, 80), (-150, -40), (-120, -190), (0, -232), (60, -290), (130, -276), (170, -206), (290, -178), (420, -226), (540, -240),
                (628, -180), (640, -70), (590, 6), (440, 14), (240, 10), (60, 34)])
    solid(c, h, ("#a48fae", "#7d6886"), "#dcc6e8")
    clipped(c, h, lambda: c.drawPath(spline([(330, -60), (520, -90), (680, -120), (660, 60), (300, 60)]), P("#e0a0ae", blur=26)))
    soft(c, spline([(230, -150), (420, -206), (560, -222), (600, -190), (440, -176), (260, -124)]), "#e6d4f0", 130, 14, h)
    soft(c, spline([(-90, -60), (10, -90), (90, -40), (40, 10), (-60, 20)]), "#c7b2d2", 130, 22, h)
    for k in range(3):
        c.drawPath(spline([(190 + k * 22, -168 + k * 2), (178 + k * 24, -128), (196 + k * 26, -92)], False), P(C("#55425f", 130), 6, 2))
    c.drawPath(spline([(80, 20), (260, 4), (440, 8), (580, -2)], False), P(C("#6e3f52", 190), 7))
    ell(c, 530, -197, 36, 22, P("#8f7a9a"))
    ell(c, 532, -200, 27, 15, P("#2a1c30"))
    for x, y in ((420, -70), (460, -96), (500, -60), (540, -100), (570, -64), (450, -40)):
        ell(c, x, y, 5, 5, P("#5a3f56"))


def croc_neck(c):
    n = spline([(40, 80), (-60, 190), (-300, 300), (-700, 380), (-700, -200), (-400, -190), (-160, -150), (0, -120)])
    for k in range(8):
        x = -60 - k * 76
        c.drawPath(spline([(x + 40, -120 - k * 9, 1), (x - 4, -196 - k * 9, 1), (x - 44, -126 - k * 9, 1)]), P("#2c6b34"))
        c.drawPath(spline([(x + 40, -120 - k * 9, 1), (x - 4, -196 - k * 9, 1), (x - 44, -126 - k * 9, 1)]), P("#8dffa0", 4))
    solid(c, n, ("#3f8c46", "#7c9a4e", "#d8d49a"), "#8dffa0")

    def scales():
        for i in range(11):
            for j in range(4):
                c.drawRoundRect(skia.Rect.MakeXYWH(-90 - i * 62, -110 + j * 62 + (i % 2) * 20, 50, 48), 14, 14,
                                P(skia.Color(20, 60, 28, 95), 5))
    clipped(c, n, scales)


CROC_T = [(150, 26), (196, 34), (244, 46), (290, 30), (334, 40), (384, 56), (430, 32), (474, 38), (520, 58), (566, 40), (606, 34)]


def croc_lower(c):
    for x, h in CROC_T:
        tooth(c, x - 22, 10, 30, h * 0.95, True)
    j = spline([(-70, 20), (60, 24), (300, 14), (500, 10), (622, 0), (650, 28), (600, 66), (420, 74), (200, 92), (0, 120), (-90, 90)])
    solid(c, j, ("#c9cf8e", "#8f9a5a"), "#e6ffb0")


def croc_upper(c):
    for x, h in CROC_T:
        tooth(c, x, -4, 32, h)
    h = spline([(-60, 60), (-130, -30), (-110, -120), (0, -150), (40, -206), (110, -204), (150, -142), (280, -100), (460, -86), (560, -112),
                (628, -116), (670, -66), (656, -8), (600, 8), (480, -6), (380, 12), (240, 0), (60, 26)])
    solid(c, h, ("#56b25c", "#2f7038"), "#9dffac")

    def tex():
        rng = random.Random(8)
        for i in range(60):
            x = rng.uniform(-90, 640)
            c.drawPath(spline([(x, rng.uniform(-120, 0)), (x + 14, rng.uniform(-120, 0) * 0.2 - 50), (x + 26, -60)]), P(skia.Color(20, 60, 28, 26)))
        for i in range(14):
            ell(c, 170 + i * 34, -62 + 12 * math.sin(i * 1.7), 13, 9, P(skia.Color(18, 60, 26, 110), 4))
        for i in range(8):
            ell(c, -80 + i * 26, -46 + 20 * math.sin(i * 2.1), 15, 12, P(skia.Color(18, 60, 26, 110), 4))
    clipped(c, h, tex)
    soft(c, spline([(-100, -20), (0, -50), (100, -20), (50, 24), (-60, 50)]), "#a9d977", 120, 20, h)
    soft(c, spline([(160, -130), (300, -92), (470, -80), (600, -106), (600, -90), (460, -64), (300, -74), (170, -106)]), "#c9ffb0", 110, 9, h)
    c.drawPath(spline([(60, 22), (240, -2), (380, 9), (480, -8), (600, 5), (652, -8)], False), P(C("#143a1b", 200), 6))
    ell(c, 622, -92, 23, 14, P("#2f7038"))
    ell(c, 624, -93, 16, 9, P("#0d2511"))


def trex_neck(c):
    n = spline([(30, 120), (-20, 300), (60, 700), (-700, 700), (-700, 60), (-520, -140), (-300, -230), (-100, -220)])
    solid(c, n, ("#a5502e", "#c98a55", "#7a3d25"), "#ff9d66")

    def st():
        for k in range(6):
            c.drawPath(spline([(-110 - k * 95, -260, 1), (-60 - k * 95, -10), (-90 - k * 95, 170, 1), (-140 - k * 95, 0)]), P(skia.Color(60, 18, 12, 170), blur=5))
    clipped(c, n, st)


TREX_T = [(150, 34), (196, 52), (244, 72), (294, 92), (346, 82), (396, 96), (446, 76), (492, 60), (530, 44)]


def trex_lower(c):
    for x, h in TREX_T:
        tooth(c, x - 24, 12, 38, h * 0.7, True, curve=-8)
    j = spline([(-70, 10), (60, 26), (280, 18), (470, 8), (548, 0), (580, 34), (556, 96), (440, 126), (240, 128), (60, 170), (-70, 130)])
    solid(c, j, ("#c9804f", "#7a3d25"), "#ffb27a")


def trex_upper(c):
    for x, h in TREX_T:
        tooth(c, x, -8, 42, h, curve=-12)
    h = spline([(-40, 80), (-130, -40), (-130, -210), (-40, -290), (60, -302), (110, -340), (176, -318), (204, -262), (330, -246), (400, -262),
                (520, -214), (590, -130), (586, -40), (546, 4), (400, 10), (260, 2), (60, 30)])
    solid(c, h, ("#c4582f", "#8c3a20"), "#ffa069")

    def st():
        for x0, w in ((-60, 34), (20, 30), (250, 34), (330, 30), (410, 28), (480, 22)):
            c.drawPath(spline([(x0, -350, 1), (x0 + w + 16, -230), (x0 + 10, -120, 1), (x0 - w, -220)]), P(skia.Color(60, 16, 10, 170), blur=5))
        rng = random.Random(6)
        for _ in range(110):
            ell(c, rng.uniform(-110, 570), rng.uniform(-240, 0), 7, 5, P(skia.Color(60, 16, 10, 60), 3))
    clipped(c, h, st)
    c.drawPath(spline([(60, -286), (124, -336), (200, -262), (150, -252)]), P("#5e2314"))
    soft(c, spline([(-90, -90), (10, -130), (110, -70), (70, 0), (-40, 50)]), "#f08a55", 150, 24, h)
    soft(c, spline([(210, -254), (330, -238), (410, -250), (510, -205), (500, -186), (400, -222), (300, -212), (220, -226)]), "#ffc08a", 150, 10, h)
    soft(c, spline([(200, -60), (400, -50), (590, -70), (560, 10), (400, 16), (200, 10)]), "#e9a066", 170, 16, h)
    c.drawPath(spline([(70, 26), (260, 0), (400, 8), (546, 2), (580, -30)], False), P(C("#4a120b", 220), 8))
    for k in range(6):
        ell(c, 250 + k * 46, -246 - 9 * math.sin(k * 0.9) + k * k * 1.6, 17, 11, P("#5e2314"))
        ell(c, 248 + k * 46, -250 - 9 * math.sin(k * 0.9) + k * k * 1.6, 10, 5, P("#b5613a"))
    c.drawPath(spline([(204, -170), (226, -110), (214, -60)], False), P(C("#4a120b", 120), 8, 4))
    ell(c, 526, -162, 28, 18, P("#8c3a20"))
    ell(c, 528, -164, 20, 12, P("#1f0805"))
    ell(c, 252, -120, 34, 24, P(skia.Color(50, 14, 8, 110), blur=10))


def mega_neck(c):
    b = spline([(60, -60), (40, 160), (-60, 300), (-300, 420), (-760, 470), (-760, -470), (-420, -440), (-100, -330)])
    fin = spline([(-330, -400), (-420, -560), (-560, -640, 1), (-560, -400)])
    solid(c, fin, ("#3c5f86", "#22395a"), "#7fc4ff")
    solid(c, b, ("#3c6794", "#34557c", "#dfeaf2", "#aebfcd"), "#7fc4ff")
    for k in range(5):
        c.drawPath(spline([(-170 - k * 56, -150), (-200 - k * 56, 0), (-176 - k * 56, 150)], False), P("#14263e", 13))
    for x, y in ((-90, -260), (-130, -228)):
        c.drawPath(spline([(x, y), (x + 60, y + 44), (x + 150, y + 50)], False), P(skia.Color(190, 220, 245, 120), 6))


MEGA_T = [(110, 44), (162, 62), (218, 80), (278, 94), (340, 96), (400, 84), (452, 62)]


def mega_tri(c, x, y, w, h, up):
    s = -1 if up else 1
    p = spline([(x - w / 2, y - s * 8, 1), (x - w * 0.16, y + s * h * 0.55), (x, y + s * h, 1), (x + w * 0.16, y + s * h * 0.55), (x + w / 2, y - s * 8, 1)])
    c.drawPath(p, grad(P("#ffffff"), y + s * h, y, "#ffffff", "#c8d2d8"))
    c.drawPath(p, P(skia.Color(20, 30, 50, 170), 2.5))


def mega_lower(c):
    for x, h in MEGA_T:
        mega_tri(c, x + 24, 6, 50, h * 0.5, True)
    for x, h in MEGA_T:
        mega_tri(c, x - 14, 18, 56, h * 0.8, True)
    j = spline([(-70, 0), (60, 30), (240, 22), (400, 10), (474, 4), (500, 34), (470, 96), (330, 140), (120, 180), (-60, 190)])
    solid(c, j, ("#f1f6fa", "#93a6b6"), "#bfe2ff")
    c.drawPath(spline([(10, 24), (240, 26), (474, 10)], False), P("#d8707c", 16))


def mega_upper(c):
    for x, h in MEGA_T:
        mega_tri(c, x + 22, -14, 50, h * 0.55, False)
    for x, h in MEGA_T:
        mega_tri(c, x - 4, -10, 62, h, False)
    h = spline([(-60, 80), (-190, 20), (-240, -180), (-160, -350), (60, -372), (300, -330), (500, -262), (640, -190, 1), (590, -116),
                (500, -50), (450, 0), (280, 4), (120, 6), (40, 30)])
    solid(c, h, ("#4a7db0", "#3a628f", "#e8f0f6"), "#8fd0ff", y=(-372, -20))
    c.drawPath(spline([(60, 14), (240, -2), (450, -8)], False), P("#d8707c", 16))
    soft(c, spline([(-60, -344), (160, -352), (380, -300), (560, -226), (540, -210), (340, -270), (140, -318), (-60, -312)]), "#cfeaff", 150, 12, h)
    for x, y, L in ((330, -250, 84), (352, -262, 70), (376, -262, 52)):
        c.drawPath(spline([(x, y), (x + 10, y + L * 0.5), (x - 6, y + L)], False), P("#21405f", 8))
        c.drawPath(spline([(x + 3, y), (x + 13, y + L * 0.5), (x - 3, y + L)], False), P("#a8c8e2", 3))
    soft(c, spline([(140, -190), (260, -170), (360, -160), (340, -130), (200, -140)]), "#23405f", 120, 14, h)
    ell(c, 566, -178, 15, 7, P("#14263e"))
    for i in range(12):
        ell(c, 420 + (i % 6) * 26, -170 + (i // 6) * 26 + i % 3 * 5, 3.5, 3.5, P("#14263e"))
    c.drawPath(spline([(-40, -300), (40, -262), (150, -250)], False), P(skia.Color(200, 228, 250, 140), 6))


# force en newtons ; eye = (x, y, rayon) ; bite = distance charnière-objet ; teeth = longueur cumulée des dents
ANIMALS = [
    dict(name="HUMAN", force=1000, col="#ffc08a", iris="#4aa3ff", eye=(168, -170, 29), bite=175, teeth=36, scale=1.15, obj=0.62,
         tongue=150, split=0.24, cheek=human_cheek, parts=(human_neck, human_lower, human_upper), voice=170),
    dict(name="LION", est=True, force=4000, col="#ffb347", iris="#ffcf3a", eye=(190, -180, 27), bite=325, teeth=60, scale=1.05, obj=0.95,
         tongue=330, parts=(lion_neck, lion_lower, lion_upper), voice=85),
    dict(name="HYENA", extra=True, force=4500, col="#e8c88c", iris="#ff9d2e", eye=(150, -156, 32), bite=335, teeth=70, scale=1.05, obj=0.95,
         tongue=330, parts=(hyena_neck, hyena_lower, hyena_upper), voice=130),
    dict(name="HIPPO", force=8100, col="#d9a6ff", iris="#c98a4a", eye=(104, -228, 27), bite=385, teeth=66, scale=1.0, obj=0.95,
         tongue=360, parts=(hippo_neck, hippo_lower, hippo_upper), voice=62),
    dict(name="CROCODILE", force=16460, col="#7dff8e", iris="#f4ff4a", eye=(78, -164, 27), bite=440, teeth=84, scale=1.0, obj=0.95,
         tongue=0, parts=(croc_neck, croc_lower, croc_upper), voice=54),
    dict(name="T-REX", est=True, force=35000, col="#ff7d4d", iris="#ffe14a", eye=(136, -232, 34), bite=420, teeth=120, scale=1.0, obj=0.90,
         tongue=350, parts=(trex_neck, trex_lower, trex_upper), voice=46),
    dict(name="MEGALODON", est=True, force=182000, col="#6cc3ff", iris="#0a0f1c", eye=(262, -232, 30), bite=350, teeth=92, scale=1.08, obj=0.80,
         tongue=0, parts=(mega_neck, mega_lower, mega_upper), voice=40),
]


# ------------------------------------------------------------------ objets (centrés en 0,0, hauteur env. 170)
def walnut(c):
    p = spline([(0, -84), (70, -62), (100, 0), (70, 62), (0, 84), (-70, 62), (-100, 0), (-70, -62)])
    solid(c, p, ("#dba766", "#8a5626"), "#ffd79a", rim_w=4)

    def w():
        for k in range(9):
            y = -70 + k * 17
            c.drawPath(spline([(-100, y), (-60, y + 9 * math.sin(k * 2)), (-20, y - 8), (24, y + 9 * math.cos(k)), (62, y - 6), (100, y + 4)], False),
                       P(skia.Color(90, 50, 18, 150), 6))
        c.drawPath(spline([(-100, 0), (0, 7), (100, 0)], False), P("#6b3d16", 9))
    clipped(c, p, w)


def coconut(c):
    p = skia.Path().addOval(skia.Rect.MakeLTRB(-94, -88, 94, 88))
    solid(c, p, ("#9a6236", "#472409"), "#e0a068", rim_w=4)
    rng = random.Random(1)

    def w():
        for _ in range(170):
            x, y = rng.uniform(-94, 94), rng.uniform(-88, 88)
            c.drawLine(x, y, x + rng.uniform(-8, 8), y + rng.uniform(10, 26), P(skia.Color(*rng.choice(((200, 140, 85), (50, 24, 8))), 110), 3))
    clipped(c, p, w)
    for x, y in ((34, -30), (62, -4), (30, 10)):
        ell(c, x, y, 11, 12, P("#1c0c04"))


def lego(c):
    for x in (-52, 18):
        r = skia.Rect.MakeXYWH(x, -84, 54, 34)
        c.drawRoundRect(r, 7, 7, grad(P("#ffffff"), -84, -50, "#ff7a6e", "#d21f1f"))
        c.drawRoundRect(r, 7, 7, P("#ff9d94", 4))
    p = skia.Path().addRoundRect(skia.Rect.MakeLTRB(-92, -54, 92, 84), 9, 9)
    solid(c, p, ("#ff3b34", "#b30f14"), "#ff9d94", rim_w=4, shade=0.35)


def padlock(c):
    s = skia.Path()
    s.moveTo(-44, 0)
    s.lineTo(-44, -34)
    s.cubicTo(-44, -98, 44, -98, 44, -34)
    s.lineTo(44, 0)
    c.drawPath(s, P("#5a6675", 28))
    c.drawPath(s, P("#c7d4e2", 18))
    c.drawPath(s, P("#ffffff", 4))
    p = skia.Path().addRoundRect(skia.Rect.MakeLTRB(-80, -24, 80, 86), 16, 16)
    solid(c, p, ("#ffd75a", "#a86a10"), "#fff0a8", rim_w=4)
    ell(c, 0, 22, 15, 15, P("#3a2204"))
    c.drawRect(skia.Rect.MakeLTRB(-6, 24, 6, 58), P("#3a2204"))


def brick(c):
    p = skia.Path().addRoundRect(skia.Rect.MakeLTRB(-124, -70, 124, 70), 8, 8)
    solid(c, p, ("#d8694a", "#86311d"), "#ffab8e", rim_w=4)
    rng = random.Random(5)
    clipped(c, p, lambda: [ell(c, rng.uniform(-124, 124), rng.uniform(-70, 70), rng.uniform(2, 6), rng.uniform(2, 4),
                               P(skia.Color(*rng.choice(((60, 18, 8), (250, 170, 140))), 100))) for _ in range(150)])
    for x in (-66, 0, 66):
        ell(c, x, 0, 20, 20, P("#4a160a"))
        ell(c, x, 4, 17, 16, P("#2a0b05"))


def chain(c):
    def link(x, w, h, front):
        r = skia.Rect.MakeLTRB(x - w / 2, -h / 2, x + w / 2, h / 2)
        q = min(w, h) / 2
        c.drawRoundRect(r, q, q, P("#38424f", 36))
        c.drawRoundRect(r, q, q, P("#97a6b7", 28))
        c.save()
        c.translate(-2, -5)
        c.drawRoundRect(r, q, q, P("#e6f0fa", 7))
        c.restore()
    link(-88, 116, 96, 1)
    link(88, 116, 96, 1)
    link(0, 104, 118, 1)
    c.save()
    c.clipRect(skia.Rect.MakeLTRB(-60, 0, -10, 90))
    link(-88, 116, 96, 1)
    c.restore()


def bowling(c):
    p = skia.Path().addCircle(0, 0, 90)
    solid(c, p, ("#7a4dff", "#1f0c66"), "#c4adff", rim_w=4)

    def w():
        for k in range(7):
            c.drawPath(spline([(-100, -70 + k * 26), (-30, -90 + k * 30), (30, -40 + k * 22), (100, -80 + k * 30)], False),
                       P(skia.Color(230, 120, 255, 70), 9, 4))
        ell(c, -34, -46, 26, 15, P(skia.Color(255, 255, 255, 190), blur=7))
    clipped(c, p, w)
    for x, y in ((26, -36), (54, -22), (32, -2)):
        ell(c, x, y, 11, 11, P("#0c0430"))


def tungsten(c):
    f = spline([(-78, -56, 1), (50, -56, 1), (50, 80, 1), (-78, 80, 1)])
    t = spline([(-78, -56, 1), (-44, -84, 1), (82, -84, 1), (50, -56, 1)])
    s = spline([(50, -56, 1), (82, -84, 1), (82, 48, 1), (50, 80, 1)])
    c.drawPath(t, P("#e4edf5"))
    c.drawPath(s, grad(P("#ffffff"), -84, 80, "#6d7a88", "#333c47"))
    c.drawPath(f, grad(P("#ffffff"), -56, 80, "#b9c6d3", "#5d6976"))
    clipped(c, f, lambda: c.drawPath(spline([(-78, 30, 1), (30, -56, 1), (54, -56, 1), (-78, 60, 1)]), P(skia.Color(255, 255, 255, 80))))
    for q in (f, t, s):
        c.drawPath(q, P("#eaf6ff", 4))


# résistance en newtons ; hw = demi-largeur ; hh = demi-hauteur au point de morsure ; chips = couleurs des miettes
OBJECTS = [
    dict(name="WALNUT", res=800, fn=walnut, hw=100, hh=84, chips=("#dba766", "#8a5626", "#f3dcae"), kind="shell"),
    dict(name="COCONUT", res=1500, fn=coconut, hw=94, hh=88, chips=("#7a4a22", "#ffffff", "#f4f4ea"), kind="shell"),
    dict(name="LEGO BRICK", res=4240, fn=lego, hw=92, hh=84, chips=("#ff3b34", "#ff8a80", "#b30f14"), kind="plastic"),
    dict(name="PADLOCK", res=6000, fn=padlock, hw=80, hh=84, chips=("#ffd75a", "#c7d4e2", "#fff0a8"), kind="metal"),
    dict(name="BRICK", res=12000, fn=brick, hw=124, hh=70, chips=("#d8694a", "#86311d", "#ffab8e"), kind="stone"),
    dict(name="STEEL CHAIN", res=30000, fn=chain, hw=160, hh=76, chips=("#c7d4e2", "#ffd27a", "#ffffff"), kind="metal"),
    dict(name="BOWLING BALL", res=100000, fn=bowling, hw=90, hh=90, chips=("#7a4dff", "#c4adff", "#ff9dff"), kind="stone"),
    dict(name="TUNGSTEN CUBE", res=2500000, fn=tungsten, hw=82, hh=84, chips=("#ffffff", "#bfe2ff", "#ffd27a"), kind="metal"),
]


def mouth(c, a, up, low):
    """Intérieur de la gueule : up et low = angles (degrés) des deux mâchoires."""
    r = a["bite"] * 0.80
    if a["name"] == "HUMAN":
        r *= 1.1
    def at(d, deg, off=0):
        t = math.radians(deg)
        return (d * math.cos(t) - off * math.sin(t), d * math.sin(t) + off * math.cos(t))
    p = spline([at(-30, 0) + (1,), at(r, -up, -8) + (1,), at(r * 0.62, -up * 0.35), at(r * 0.62, low * 0.35), at(r, low, 16) + (1,)])
    pt = P("#ffffff")
    pt.setShader(skia.GradientShader.MakeRadial((0, 0), r, [C("#2a0410"), C("#8e2436")]))
    c.drawPath(p, pt)


def tongue(c, a):
    """Langue, dans le repère de la mâchoire du bas."""
    n = a["tongue"]
    if n:
        t = spline([(20, 20), (n * 0.35, -20), (n * 0.75, -12), (n, 4), (n * 0.96, 26), (n * 0.5, 34)])
        solid(c, t, ("#ff8a98", "#b03a50"), "#ffb3bd", rim_w=3)


def picture(fn, w=IW, h=IH, ox=OX, oy=OY, scale=1.0):
    s = skia.Surface(int(w * scale), int(h * scale))
    c = s.getCanvas()
    c.scale(scale, scale)
    c.translate(ox, oy)
    fn(c)
    return s.makeImageSnapshot()


def head_parts(a):
    out = []
    for k, f in enumerate(a["parts"]):
        FADE[0] = 0 if k == 0 else 400 if a["name"] == "MEGALODON" else 290
        out.append(picture(f, scale=a["scale"]))
    FADE[0] = 0
    return out


def draw_eye(c, a, mood, look=0.0, blink=0.0, strain=0.0):
    """mood : 0 calme, 1 effort, 2 sonné"""
    if a["name"] == "HUMAN":
        return human_eye(c, mood, look, min(0.92, blink), strain)
    x, y, r = a["eye"]
    lid, ridge = {"LION": ("#e3ac5f", "#8a4f20"), "HYENA": ("#a3835a", "#3b281b"), "HIPPO": ("#94809e", "#5a4866"), "CROCODILE": ("#3d8a46", "#1b4a24"),
                  "T-REX": ("#a3452a", "#4a160d"), "MEGALODON": ("#3f6b98", "#1c3658")}[a["name"]]
    if mood == 2:
        for d in (-1, 1):
            c.drawLine(x - r * 0.8, y - r * 0.8 * d, x + r * 0.8, y + r * 0.8 * d, P("#ffffff", 16))
            c.drawLine(x - r * 0.8, y - r * 0.8 * d, x + r * 0.8, y + r * 0.8 * d, P("#1a0d10", 9))
        return
    shark, slit = a["name"] == "MEGALODON", a["name"] in ("CROCODILE", "T-REX")
    ell(c, x, y, r + 11, r + 10, P(C("#12060c", 150), blur=6))
    ell(c, x, y, r + 4, r + 4, P("#180d12"))
    p = P("#ffffff")
    cols = ("#3a4660", "#05070d") if shark else (mixc(a["iris"], "#ffffff", 0.45), a["iris"], mixc(a["iris"], "#5a1400", 0.6))
    p.setShader(skia.GradientShader.MakeRadial((x + look, y + r * 0.35), r * 1.25, [C(q) for q in cols]))
    ell(c, x, y, r, r, p)
    ell(c, x + r * 0.16 + look, y, r * (0.17 if slit else 0.44), r * (0.82 if slit else 0.44), P("#08060a"))
    ell(c, x + r * 0.36, y - r * 0.24, r * 0.23, r * 0.23, P("#ffffff"))
    ell(c, x - r * 0.34, y + r * 0.42, r * 0.11, r * 0.11, P(C("#ffffff", 190)))
    cl = blink if blink > 0 else (0.42 if mood == 1 else 0.16)
    y0 = y - r + 2 * r * cl * 0.3
    y1 = min(y + r, y0 + r * (0.8 if blink <= 0 else 1.6))
    c.save()
    c.clipPath(skia.Path().addCircle(x, y, r + 5), skia.ClipOp.kIntersect, True)
    c.drawPath(spline([(x - r - 9, y - r - 12, 1), (x + r + 12, y - r - 12, 1), (x + r + 12, y1, 1), (x - r - 9, y0, 1)]), P(lid))
    c.drawLine(x - r - 9, y0, x + r + 12, y1, P("#180d12", 6))
    c.restore()
    # arcade sourcilière
    b0, b1, b2 = (x - r * 1.3, y0 - r * 0.42), (x + r * 0.2, y0 + r * 0.02), (x + r * 1.55, y1 + r * 0.12)
    c.drawPath(spline([(b0[0] + 6, b0[1] - 4), (b1[0], b1[1] - 15), (b2[0] - 4, b2[1] - 10), b2 + (1,), (b1[0], b1[1] + 7), (b0[0], b0[1] + 7)]), P(ridge))
    c.drawPath(spline([(b0[0] + 6, b0[1] - 4), (b1[0], b1[1] - 15), (b2[0] - 4, b2[1] - 10)], False), P(C(mixc(lid, "#ffffff", 0.45), 200), 4))
