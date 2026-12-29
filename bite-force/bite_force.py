#!/usr/bin/env python3
"""
Bite Force : génère une vidéo TikTok verticale (1080x1920).

Des animaux de plus en plus puissants mordent des objets de plus en plus
résistants. Chacun casse tout ce que sa force permet, puis cale. Les dessins
sont dans bite_art.py, les sons sont 100 % synthétisés.

Dépendances : pip install skia-python numpy   +  ffmpeg dans le PATH

Exemples :
    python bite_force.py                                  # version courte (environ 30 s)
    python bite_force.py --long                           # version longue (62 s, 7 animaux)
    python bite_force.py --speed 1.15                     # plus nerveux
    python bite_force.py --only LION,CROCODILE,T-REX      # moins d'animaux (vidéo plus courte)
    python bite_force.py --title "Who breaks|the last one?"
    python bite_force.py --stills 1,20,50                 # images de contrôle, sans vidéo

Pour changer un animal, un objet, une force ou une résistance : listes ANIMALS
et OBJECTS dans bite_art.py. Le résultat de chaque duel est calculé (force > résistance).
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import wave
from multiprocessing import Pool

import numpy as np
import skia

from bite_art import (ANIMALS, IH, IW, OBJECTS, OX, OY, C, P, draw_eye, ell, head_parts, mouth, picture, spline, tongue)

W, H, FPS, SR = 1080, 1920, 60, 44100
HX, HY = 300, 850                      # position de la charnière à l'écran
CX = 515                               # centre des textes, décalé à cause des boutons TikTok
# rythme : (contact, casse ou abandon, fin) en secondes pour chaque type de morsure
LONG = dict(fast=(0.18, 0.29, 0.51), new=(0.38, 1.78, 2.45), fail=(0.42, 2.30, 3.38), last=(0.6, 3.5, 5.0), enter=0.62, combo=9, end=5.4)
SHORT = dict(fast=(0.13, 0.21, 0.36), new=(0.25, 0.98, 1.38), fail=(0.25, 1.18, 1.90), last=(0.40, 2.35, 3.45), enter=0.38, combo=2, end=3.6)
FONTS = ["/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf", "C:/Windows/Fonts/arialbd.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
RED, GREEN, GOLD = "#ff4a5a", "#57ff8f", "#ffd75a"


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


# ---------------------------------------------------------------- chronologie
class Bite:
    """Une morsure. t = arrivée de l'objet, clamp = contact, hit = casse ou abandon, end = fin."""

    def __init__(self, ai, oi, t, kind, sp, pace):
        self.a, self.o, self.t, self.kind = ai, oi, t, kind
        d = pace[kind]
        self.clamp, self.hit, self.end = (t + x / sp for x in d)
        self.ok = kind in ("fast", "new")


def timeline(animals, speed, pace):
    shows, bites, t = [], [], 0.0
    for ai, a in enumerate(animals):
        t0 = t
        t += (0.0 if ai == 0 else pace["enter"]) / speed
        wins = [i for i, o in enumerate(OBJECTS) if a["force"] >= o["res"]]
        prev = max([i for i, o in enumerate(OBJECTS) if ai and animals[ai - 1]["force"] >= o["res"]], default=-1)
        for i in wins[max(0, min(prev + 1, len(wins) - 1) - pace["combo"]):]:      # les objets faciles sautés sont déjà cochés
            b = Bite(ai, i, t, "new" if i > prev else "fast", speed, pace)
            if ai == 0 and i == wins[0]:             # accroche : ça craque dès la première seconde
                b.clamp, b.hit = t + 0.02 / speed, t + 0.62 / speed
                b.end = b.hit + 0.45 / speed
            bites.append(b)
            t = b.end
        if len(wins) < len(OBJECTS):
            i = len(wins)
            b = Bite(ai, i, t, "last" if i == len(OBJECTS) - 1 else "fail", speed, pace)
            bites.append(b)
            t = b.end
        shows.append((t0, t))
        t -= 0.12
    return shows, bites, t + 0.2


# ---------------------------------------------------------------- son
def noise(rng, dur, smooth, decay):
    n = int(SR * dur)
    s = np.convolve(rng.standard_normal(n), np.ones(smooth) / smooth ** 0.5, mode="same")
    return s * np.exp(-np.arange(n) / SR * decay)


def bright(s):
    return np.diff(s, prepend=0.0)


def tone(f0, f1, dur, decay, harm=(1,)):
    t = np.arange(int(SR * dur)) / SR
    ph = 2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t * 30)) / SR
    return sum(a * np.sin(k * ph) for k, a in enumerate(harm, 1)) * np.exp(-t * decay) * np.minimum(1, t / 0.002)


def metal(rng, f, dur, decay):
    t = np.arange(int(SR * dur)) / SR
    return sum(rng.uniform(0.4, 1) * np.sin(2 * np.pi * f * r * t) * np.exp(-t * decay * (0.6 + 0.4 * r))
               for r in (1, 1.47, 2.09, 2.76, 3.9, 5.2)) / 3


def crunch(rng, kind, power):
    out = np.zeros(int(SR * 0.9))

    def put(s, t):
        i = int(t * SR)
        s = s[: len(out) - i]
        out[i:i + len(s)] += s
    put(tone(210, 62, 0.35, 11, (1, .5, .3, .15)) * (0.5 + 0.4 * power), 0)
    put(bright(noise(rng, 0.12, 2, 38)) * 0.42, 0)
    n = {"shell": 13, "plastic": 8, "stone": 20, "metal": 7}[kind]
    for _ in range(n):                                      # petits craquements en rafale
        t = 0.24 * rng.random() ** 1.8
        put(noise(rng, 0.05, int(rng.integers(2, 9)), rng.uniform(70, 160)) * rng.uniform(0.15, 0.5), t)
    if kind == "stone":
        put(noise(rng, 0.7, 22, 7) * 0.22, 0.02)
    if kind == "metal":
        put(metal(rng, 640, 0.8, 8) * 0.40, 0)
    if kind == "plastic":
        put(tone(1500, 900, 0.09, 45) * 0.4, 0)
    return out


def build_audio(animals, shows, bites, t_end, total, path):
    rng = np.random.default_rng(4)
    buf = np.zeros(int(SR * (total + 2)))
    music = np.zeros_like(buf)

    def add(s, t, g=1.0, dst=buf):
        i = max(0, int(t * SR))
        s = s[: max(0, len(dst) - i)]
        dst[i:i + len(s)] += s * g
    # boucle rythmique : une couche de plus à chaque animal
    beat, roots = 0.25, [55.0, 55.0, 65.41, 73.42]
    for k in range(int(t_end / beat)):
        t = k * beat
        ai = sum(t >= s[0] for s in shows) - 1
        f = roots[(k // 16) % 4]
        if k % 2 == 0:
            add(tone(130, 48, 0.22, 16, (1, .35, .15)), t, 0.36, music)
        if k % 4 in (0, 3) or ai >= 3:
            add(tone(f * 2, f * 2, 0.2, 13, (1, .6, .4, .25, .15)), t, 0.13, music)
        if ai >= 1:
            add(bright(noise(rng, 0.05, 1, 90)), t + beat / 2, 0.05, music)
        if ai >= 2 and k % 4 == 2:
            add(noise(rng, 0.16, 2, 26), t, 0.08, music)
        if ai >= 4:
            add(tone(f * [8, 9.514, 12, 9.514][k % 4], f * [8, 9.514, 12, 9.514][k % 4], 0.22, 12, (1, .3)), t, 0.06, music)
    for ai, (t0, _) in enumerate(shows):
        add(noise(rng, 0.4, 14, 6) * np.sin(np.linspace(0, np.pi, int(SR * 0.4))), t0, 0.16)
        if ai:                                              # grognement d'entrée
            d = 0.6
            t = np.arange(int(SR * d)) / SR
            f = animals[ai]["voice"] * (1 + 0.25 * np.sin(np.pi * t / d))
            ph = np.cumsum(f * (1 + 0.05 * np.convolve(rng.standard_normal(len(t)), np.ones(300) / 17, "same"))) / SR
            g = np.tanh(3 * (2 * (ph % 1) - 1) + 0.6 * noise(rng, d, 5, 0)) * (0.6 + 0.4 * np.sin(2 * np.pi * 27 * t))
            g = np.convolve(g, np.ones(26) / 26, "same") * np.sin(np.pi * t / d) ** 0.7
            add(g, t0 + 0.1, 0.30)
    for n, b in enumerate(bites):
        o = OBJECTS[b.o]
        pw = b.o / (len(OBJECTS) - 1)
        add(tone(420, 210, 0.07, 45, (1, .4)), b.clamp, 0.35)
        if o["kind"] == "metal":
            add(metal(rng, 1100, 0.3, 18), b.clamp, 0.18)
        d = b.hit - b.clamp
        if b.kind != "fast":                                # tension qui monte
            t = np.arange(int(SR * d)) / SR
            u = t / d
            ph = 2 * np.pi * np.cumsum(110 * 2 ** (u * 1.6)) / SR
            r = (np.sin(ph) + 0.5 * np.sin(2.01 * ph) + 0.35 * np.sin(3 * ph)) * u ** 1.5 * (0.75 + 0.25 * np.sin(2 * np.pi * (6 + 10 * u) * t))
            add(r * np.minimum(1, (d - t) / 0.02), b.clamp, 0.15)
            for _ in range(int(7 * d)):                     # craquements de plus en plus rapprochés
                add(noise(rng, 0.04, int(rng.integers(2, 7)), 120), b.clamp + d * rng.random() ** 0.5, 0.18)
        if b.ok:
            add(crunch(rng, o["kind"], pw), b.hit, 0.62 if b.kind == "fast" else 0.95)
            f = 523.25 * 2 ** ([0, 2, 4, 7, 9, 12, 14, 16][b.o] / 12)
            add(tone(f, f, 0.5, 9, (1, .3, .1)), b.hit, 0.22)
        else:
            add(metal(rng, 520, 1.4, 4), b.hit, 0.45)
            add(tone(200, 70, 0.4, 9, (1, .5, .3)), b.hit, 0.6)
            for k, f in enumerate((233, 220, 207, 175)):    # "wah wah" d'échec
                add(tone(f, f, 0.24 if k < 3 else 0.5, 5, (1, .7, .5, .35, .2)), b.hit + 0.12 + 0.17 * k, 0.13)
            if b.kind == "last":
                add(noise(rng, 2.0, 40, 2.5), b.hit, 0.2)
        # la musique s'efface sous chaque casse
        i, j = int(b.hit * SR), int((b.hit + 0.3) * SR)
        music[i:j] *= np.linspace(0.25, 1, j - i)[: len(music[i:j])]
    for k, f in enumerate((440, 523.25, 659.26, 880)):
        add(tone(f, f, 1.8, 2.6, (1, .3, .12)), t_end + 0.1 * k, 0.16)
    x = buf + music
    m = int(SR * 0.6)
    ir = np.random.default_rng(7).standard_normal(m) * np.exp(-np.arange(m) / SR * 9) * 0.014
    ir[0] = 1
    nf = 1 << (len(x) + m).bit_length()
    x = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[: int(SR * total)]
    x = np.tanh(x * 1.5) * 0.74
    x[-int(SR * .15):] *= np.linspace(1, 0, int(SR * .15))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- débris
def voronoi(o, seed, n=17):
    """Découpe le rectangle de l'objet en morceaux convexes."""
    rng = random.Random(seed)
    w, h = o["hw"] + 8, o["hh"] + 24
    pts = [(rng.uniform(-w, w) * 0.9, rng.uniform(-h, h) * 0.9) for _ in range(n)]
    cells = []
    for i, (px, py) in enumerate(pts):
        poly = [(-w, -h), (w, -h), (w, h), (-w, h)]
        for j, (qx, qy) in enumerate(pts):
            if i == j:
                continue
            nx, ny = qx - px, qy - py
            d = (nx * (px + qx) + ny * (py + qy)) / 2
            out = []
            for k in range(len(poly)):
                a, b = poly[k], poly[(k + 1) % len(poly)]
                da, db = a[0] * nx + a[1] * ny - d, b[0] * nx + b[1] * ny - d
                if da <= 0:
                    out.append(a)
                if (da < 0) != (db < 0):
                    u = da / (da - db)
                    out.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u))
            poly = out
            if not poly:
                break
        if len(poly) > 2:
            cells.append(((px, py), poly))
    return cells


def poly_path(poly):
    p = skia.Path()
    p.addPoly([skia.Point(*q) for q in poly], True)
    return p


# ---------------------------------------------------------------- rendu
G = {}
SAMP = skia.SamplingOptions(skia.CubicResampler.Mitchell())


def glow_of(img, col):
    s = skia.Surface(img.width(), img.height())
    p = skia.Paint()
    p.setImageFilter(skia.ImageFilters.Blur(26, 26, skia.TileMode.kDecal,
                                            skia.ImageFilters.ColorFilter(skia.ColorFilters.Blend(C(col), skia.BlendMode.kSrcIn))))
    s.getCanvas().drawImage(img, 0, 0, SAMP, p)
    return s.makeImageSnapshot()


def init(animals, shows, bites, t_end, title):
    face = next((skia.Typeface.MakeFromFile(f) for f in FONTS if os.path.exists(f)), None) or skia.Typeface("Arial", skia.FontStyle.Bold())
    parts = []
    for a in animals:
        im = head_parts(a)
        parts.append([(x, glow_of(x, a["col"])) for x in im])
    G.update(animals=animals, shows=shows, bites=bites, t_end=t_end, title=title.split("|"), face=face, parts=parts,
             obj=[picture(o["fn"], 400, 260, 200, 130, 2) for o in OBJECTS],
             cells=[voronoi(o, 11 + i) for i, o in enumerate(OBJECTS)])


def text(c, s, x, y, size, col="#ffffff", out=0, align=0, alpha=255, maxw=None):
    f = skia.Font(G["face"], size)
    w = f.measureText(s)
    if maxw and w > maxw:
        f.setSize(size * maxw / w)
        w = maxw
    x -= w * (align + 1) / 2 if align >= 0 else 0
    b = skia.TextBlob.MakeFromString(s, f)
    if out:
        p = P("#000000", out)
        p.setAlpha(alpha)
        c.drawTextBlob(b, x, y, p)
    p = P(col)
    p.setAlpha(alpha)
    c.drawTextBlob(b, x, y, p)
    return w


def draw_obj(c, oi, scale, sx=1.0, sy=1.0, crack=0.0, hot=0.0):
    o = OBJECTS[oi]
    c.save()
    c.scale(scale * sx, scale * sy)
    c.saveLayer(skia.Rect.MakeLTRB(-200, -130, 200, 130))
    c.drawImageRect(G["obj"][oi], skia.Rect.MakeLTRB(-200, -130, 200, 130), SAMP)
    if crack > 0:
        for _, poly in G["cells"][oi]:
            for k in range(len(poly)):
                a, b = poly[k], poly[(k + 1) % len(poly)]
                far = min(math.hypot(a[0], abs(a[1]) - o["hh"]), math.hypot(b[0], abs(b[1]) - o["hh"])) / 130
                g = min(1, (crack - far) * 3)
                if g > 0:
                    e = (a[0] + (b[0] - a[0]) * g, a[1] + (b[1] - a[1]) * g)
                    for col, w in (("#140408", 7), ("#fff0c0", 2.2)):
                        p = P(col, w)
                        p.setBlendMode(skia.BlendMode.kSrcATop)
                        c.drawLine(*a, *e, p)
    if hot > 0:
        p = P(skia.Color(255, 70, 40, int(120 * hot)))
        p.setBlendMode(skia.BlendMode.kSrcATop)
        c.drawPaint(p)
    c.restore()
    c.restore()


def n_fmt(v):
    return f"{int(round(v)):,} N"


def halo(c, x, y, r, col, a):
    p = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
    p.setShader(skia.GradientShader.MakeRadial((x, y), r, [C(col, int(a)), C(col, 0)]))
    c.drawCircle(x, y, r, p)


def debris(c, b, age, bx, by, q):
    """Morceaux + miettes : position calculée directement depuis l'âge."""
    o = OBJECTS[b.o]
    rng = random.Random(b.o * 31 + b.a)
    fast = b.kind == "fast"
    if age < 1.3:
        for (px, py), poly in G["cells"][b.o]:
            v = rng.uniform(420, 1000)
            ang = math.atan2(py, px + 30) + rng.uniform(-0.5, 0.5)
            sp, vy = rng.uniform(-11, 11), math.sin(ang) * v - 380
            x = bx + px * q + (math.cos(ang) * v + 170) * age
            y = by + py * q + vy * age + 1500 * age * age
            c.save()
            c.translate(x, y)
            c.rotate(math.degrees(sp * age))
            c.scale(q, q)
            c.translate(-px, -py)
            c.clipPath(poly_path(poly), skia.ClipOp.kIntersect, True)
            c.drawImageRect(G["obj"][b.o], skia.Rect.MakeLTRB(-200, -130, 200, 130), SAMP)
            c.restore()
    for _ in range(35 if fast else 110):
        life = rng.uniform(0.35, 1.1)
        a, v = rng.uniform(0, 2 * math.pi), rng.uniform(150, 1300)
        r, col = rng.uniform(3, 10), rng.choice(o["chips"])
        if age < life:
            s = (1 - math.exp(-2.5 * age)) / 2.5
            ell(c, bx + math.cos(a) * v * s, by + math.sin(a) * v * s - 120 * age + 900 * age * age,
                r * (1 - age / life) + 1, r * (1 - age / life) + 1, P(col))
    if age < 0.45:
        k = age / 0.45
        c.drawCircle(bx, by, 80 + (250 if fast else 620) * (1 - (1 - k) ** 2),
                     P(skia.Color(255, 255, 255, int((110 if fast else 200) * (1 - k))), 14 * (1 - k) + 1))


def stamp(c, s, x, y, age, col, size=112):
    if 0 <= age < 0.95:
        k = 1 + 0.3 * math.exp(-age * 16)
        al = int(255 * min(1, (0.95 - age) / 0.2))
        c.save()
        c.translate(x, y)
        c.rotate(-7)
        c.scale(k, k)
        text(c, s, 0, 0, size, col, 22, alpha=al, maxw=820)
        c.restore()


def scoreboard(c, t):
    an = G["animals"]
    text(c, "FINAL RANKING", CX, 505, 66, GOLD, 12)
    order = sorted(an, key=lambda a: -a["force"])
    for i, a in enumerate(order):
        u = ease((t - 0.06 * (len(order) - 1 - i)) / 0.25)
        if u <= 0:
            continue
        y = 610 + (i + (7 - len(order)) / 2) * 92
        x = lerp(-900, 0, u)
        n = sum(a["force"] >= o["res"] for o in OBJECTS)
        c.drawRoundRect(skia.Rect.MakeXYWH(x + 75, y - 58, 880, 80), 20, 20, P(C(a["col"], 38)))
        c.drawRoundRect(skia.Rect.MakeXYWH(x + 75, y - 58, 880, 80), 20, 20, P(C(a["col"], 200), 3))
        text(c, f"{i + 1}", x + 120, y, 46, a["col"])
        text(c, a["name"], x + 160, y, 46, "#ffffff", align=-1)
        text(c, "~" + n_fmt(a["force"]) + ("*" if a.get("est") else ""), x + 790, y - 2, 36, "#cdc8e6", align=1)
        text(c, f"{n}/{len(OBJECTS)}", x + 930, y, 46, GOLD, align=1)
    u = ease((t - 0.6) / 0.25)
    if u > 0:
        al = int(255 * u)
        halo(c, CX, 1330, 260, "#bfe2ff", 70 * u)
        c.save()
        c.translate(CX - 250, 1330 + 6 * math.sin(t * 4))
        draw_obj(c, len(OBJECTS) - 1, 0.85)
        c.restore()
        text(c, "STILL UNBROKEN", CX - 150, 1325, 50, "#ffffff", 8, -1, al)
        text(c, "What should bite it next?", CX - 150, 1378, 38, GOLD, 6, -1, al)
    text(c, "~ approximate   * estimated from skulls and models", CX, 1475, 27, "#cdc8e6", alpha=al if u > 0 else 0)


def scene(c, t, frame):
    an, shows, bites = G["animals"], G["shows"], G["bites"]
    ai = max(i for i, s in enumerate(shows) if t >= s[0])
    a = an[ai]
    t0, t1 = shows[ai]
    mine = [b for b in bites if b.a == ai]
    b = max((x for x in mine if t >= x.t), key=lambda x: x.t, default=mine[0])
    o = OBJECTS[b.o]
    q = a["obj"]
    S = a["scale"]
    final = b.kind == "last"
    ratio = min(1, a["force"] / o["res"])

    # --- phase de la morsure
    prog = min(1, max(0, (t - b.clamp) / (b.hit - b.clamp)))
    pressing = b.clamp <= t < b.hit
    after = t - b.hit
    if b.ok:
        fill = prog ** 1.5
    else:                                   # monte vite, puis bute sur la force max de l'animal
        fill = ratio * (1 - (1 - min(1, prog / 0.62)) ** 2)
        fill *= 1 - (0.012 * abs(math.sin(t * 28)) if prog > 0.6 and after < 0 else 0)
        if after > 0:
            fill = ratio
    strain = fill if b.ok else min(1, prog * 1.4)

    # --- angles
    def touch(oi, sq=1.0):
        return 2 * math.asin(min(0.96, (2 * OBJECTS[oi]["hh"] * q / S * sq + a["teeth"]) / (2 * a["bite"])))
    th_t, th_open = touch(b.o), touch(b.o) + math.radians(17)
    sq = 1.0
    if t < b.clamp:
        u = (t - b.t) / (b.clamp - b.t)
        start = math.radians(7) if b is not mine[0] else th_open
        th = lerp(start, th_open, ease(u / 0.6)) if u < 0.72 else lerp(th_open, th_t, ((u - 0.72) / 0.28) ** 2)
    elif pressing:
        if b.ok:
            sq = 1 - (0.13 if o["kind"] != "plastic" else 0.24) * prog ** 2
        th = touch(b.o, sq)
    elif b.ok:
        th = lerp(touch(b.o, 0.85), math.radians(7), min(1, after / 0.06))
    else:
        th = th_t + math.radians(20) * min(1, after / 0.07) * (0.75 + 0.25 * math.cos(after * 9))
    # --- entrée, sortie, secousses
    rng = random.Random(frame)
    x_off = -950 * (1 - (ease((t - t0) / 0.4) if ai else 1)) - 1100 * ease((t - (t1 - 0.22)) / 0.22)
    jit = 7 * strain ** 2 if pressing and b.kind != "fast" else 0
    shake = 0.0
    for z in bites:
        if 0 <= t - z.hit < 0.6:
            shake += {"fast": 9, "new": 20 + 2.5 * z.o, "fail": 15, "last": 50}[z.kind] * math.exp(-(t - z.hit) * 9)
    c.translate(rng.uniform(-shake, shake), rng.uniform(-shake, shake))
    jx, jy = rng.uniform(-jit, jit), rng.uniform(-jit, jit)
    recoil = 60 * math.exp(-after * 3) * math.sin(min(1, after / 0.12) * math.pi / 2) if not b.ok and after > 0 else 0
    lunge = 24 * math.exp(-((t - b.clamp) / 0.09) ** 2)
    hx, hy = HX + x_off + jx - recoil + lunge, HY + jy + 5 * math.sin(t * 3)
    sp = a.get("split", 0.45)                # part de l'ouverture prise par le haut de la tête
    up, low = math.degrees(th) * sp, math.degrees(th) * (1 - sp)
    m = th * (0.5 - sp)
    bx, by = HX + S * a["bite"] * math.cos(m), HY + S * a["bite"] * math.sin(m)

    halo(c, 520 + x_off * 0.3, 800, 720, a["col"], 62)
    # --- animal
    ims = G["parts"][ai]
    rots = (0, low, -up)

    def part(k, glow, alpha=1.0):
        c.save()
        c.translate(hx, hy)
        c.rotate(rots[k])
        p = skia.Paint(AntiAlias=True)
        p.setAlphaf(alpha)
        c.drawImage(ims[k][glow], -OX * S, -OY * S, SAMP, p)
        c.restore()
    for k in range(3):
        part(k, 1, 0.75)
    part(0, 0)
    c.save()
    c.translate(hx, hy)
    c.scale(S, S)
    mouth(c, a, up, low)
    c.rotate(low)
    tongue(c, a)
    c.restore()

    # --- objet
    ox, oy = bx, by
    show = t >= b.t and (not b.ok or t < b.hit)
    if show:
        if t < b.clamp:
            u = (t - b.t) / (b.clamp - b.t)
            if t0 > 0 or b is not mine[0]:
                ox = lerp(1330, bx, 1 - (1 - min(1, u / 0.7)) ** 3)
        elif pressing:
            ox, oy = bx + jx, by + jy
        elif after > 0:                      # l'objet reste là, intact
            ox += 40 * math.exp(-after * 6) * math.sin(after * 30)
            ox += 900 * ease((t - (t1 - 0.22)) / 0.22)
            oy += 0
        halo(c, ox, oy, 210 * q + 60, o["chips"][0], 70 + 90 * strain * pressing)
        c.save()
        c.translate(ox, oy)
        crack = prog ** 1.3 * 1.15 if b.ok and pressing and b.kind != "fast" else 0
        draw_obj(c, b.o, q, 1 + (1 - sq) * 0.5, sq, crack, 0.8 * strain if final and pressing else 0)
        c.restore()
    part(1, 0)
    if "cheek" in a:
        c.save()
        c.translate(hx, hy)
        c.scale(S, S)
        a["cheek"](c, a, up, low)
        c.restore()
    part(2, 0)
    c.save()
    c.translate(hx, hy)
    c.rotate(-up)
    c.scale(S, S)
    dazed = not b.ok and after > 0.05
    bl = (t * 0.45 + ai * 0.37 + 0.4) % 1
    draw_eye(c, a, 2 if dazed else 1 if pressing else 0, 0 if pressing else 2, 1.2 if bl < 0.03 else 0, strain if pressing else 0)
    c.restore()
    if dazed:                                # étoiles qui tournent autour de la tête
        ex, ey = a["eye"][0] * S, a["eye"][1] * S
        for k in range(5):
            w = after * 5 + k * 2 * math.pi / 5
            sx, sy = hx + ex + 150 * math.cos(w), hy + ey - 90 + 34 * math.sin(w)
            pts = []
            for j in range(10):
                rr, g = (21 if j % 2 == 0 else 9), j * math.pi / 5 + w
                pts.append((sx + rr * math.sin(g), sy - rr * math.cos(g), 1))
            c.drawPath(spline(pts), P(GOLD))
    # --- étincelles pendant l'effort
    if pressing and b.kind != "fast" and strain > 0.3:
        for _ in range(int((26 if final else 12) * strain)):
            s = rng.choice((-1, 1))
            y0 = by + s * o["hh"] * q * sq
            g, d = rng.uniform(-math.pi, math.pi), rng.uniform(20, 130 if final else 80)
            x0 = bx + rng.uniform(-40, 40) * q
            c.drawLine(x0 + math.cos(g) * d * 0.4, y0 + math.sin(g) * d * 0.4, x0 + math.cos(g) * d, y0 + math.sin(g) * d,
                       P(rng.choice(("#fff3b0", GOLD, "#ffffff")), rng.uniform(2, 5), add=True))
    # --- débris et dents cassées
    for z in bites:
        age = t - z.hit
        if not 0 <= age < 1.4:
            continue
        za = an[z.a]
        zx, zy = HX + za["scale"] * za["bite"], HY + 8
        if z.ok:
            debris(c, z, age, zx, zy, za["obj"])
            if z.kind == "new":
                halo(c, zx, zy, 700, "#ffffff", 170 * math.exp(-age * 9))
        else:
            tr = random.Random(z.a)
            for k in range(14 if z.kind == "last" else 1 + (z.a % 2)):
                g, v = tr.uniform(-2.6, -0.4), tr.uniform(500, 1250)
                c.save()
                c.translate(zx - 20 + math.cos(g) * v * age, zy - 40 + math.sin(g) * v * age + 1500 * age * age)
                c.rotate(age * tr.uniform(-900, 900))
                k2 = 1.5 if z.kind == "last" else 1.1
                c.drawPath(spline([(-17 * k2, -26 * k2, 1), (17 * k2, -26 * k2, 1), (7 * k2, 6), (0, 34 * k2, 1), (-7 * k2, 6)]), P("#ffffff"))
                c.restore()
            halo(c, zx, zy, 600 if z.kind == "last" else 320, "#ffffff" if z.kind == "last" else RED, 190 * math.exp(-age * 6))
    return ai, b, fill, prog, after, ratio, ease((t - t0) / 0.3) if ai else 1


def hud(c, t, ai, b, fill, prog, after, ratio, vis):
    a, o = G["animals"][ai], OBJECTS[b.o]
    n = len(OBJECTS)
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeLinear([(0, 1120), (0, 1240)], [C("#04040c", 0), C("#04040c", 255)]))
    c.drawRect(skia.Rect.MakeLTRB(-60, 1120, W + 60, H + 60), p)
    # noms et forces
    al = int(255 * vis)
    text(c, a["name"], 70, 1232, 66, a["col"], 12, -1, al, 420)
    text(c, "bite ~" + n_fmt(a["force"]) + ("*" if a.get("est") else ""), 72, 1278, 34, "#cdc8e6", 6, -1, al)
    text(c, o["name"], 960, 1232, 54, "#ffffff", 12, 1, 255, 410)
    text(c, "breaks at ~" + n_fmt(o["res"]), 958, 1278, 34, "#cdc8e6", 6, 1)
    # jauge
    x0, x1, y0, y1 = 70, 960, 1302, 1366
    r = skia.Rect.MakeLTRB(x0, y0, x1, y1)
    c.drawRoundRect(r, 32, 32, P("#1c1836"))
    f = min(1, max(0, 0 if t < b.clamp else (1 if after >= 0 and b.ok else fill)))
    if f > 0.004:
        c.save()
        c.clipRRect(skia.RRect.MakeRectXY(r, 32, 32), skia.ClipOp.kIntersect, True)
        g = skia.Paint()
        g.setShader(skia.GradientShader.MakeLinear([(x0, 0), (x1, 0)], [C("#3dd8ff"), C(GOLD), C("#ff5a3d")]))
        if b.ok and after >= 0:
            g = P(GREEN)
        elif after >= 0:
            g = P("#a3203a")
        c.drawRect(skia.Rect.MakeLTRB(x0, y0, lerp(x0, x1, f), y1), g)
        c.drawRect(skia.Rect.MakeLTRB(lerp(x0, x1, f) - 6, y0, lerp(x0, x1, f), y1), P("#ffffff"))
        c.restore()
    c.drawRoundRect(r, 32, 32, P(GREEN if b.ok and after >= 0 else RED if after >= 0 and not b.ok else "#ffffff", 5))
    val = f * o["res"] if after < 0 or b.ok else a["force"]
    lab = n_fmt(val) if t >= b.clamp else "0 N"
    if not b.ok and after >= 0:
        lab = f"MAXED OUT AT {n_fmt(a['force'])}"
    text(c, lab, CX, 1350, 45, "#ffffff", 10)
    # échelle des objets : le dernier reste caché jusqu'à son tour
    mine = [z for z in G["bites"] if z.a == ai]
    done = {z.o for z in mine if z.ok and t >= z.hit} | set(range(mine[0].o))
    seen = max(z.o for z in G["bites"] if t >= z.t)
    for i in range(n):
        x, y = 70 + 890 * (i + 0.5) / n, 1450
        cur = i == b.o
        k = 0.50 + 0.07 * cur * (1 + 0.3 * math.sin(t * 9))
        box = skia.Rect.MakeLTRB(x - 50, y - 50, x + 50, y + 50)
        c.drawRoundRect(box, 18, 18, P(C(GREEN, 40) if i in done else C("#ffffff", 26 if cur else 12)))
        c.drawRoundRect(box, 18, 18, P(C(GREEN) if i in done else C(a["col"]) if cur else C("#ffffff", 60), 4))
        if i > seen and i == n - 1:
            text(c, "?", x, y + 24, 68 + 6 * math.sin(t * 6), GOLD, 8)
        else:
            c.save()
            c.translate(x, y)
            c.scale(min(1, 88 / OBJECTS[i]["hw"]), min(1, 88 / OBJECTS[i]["hw"]))
            if i not in done and not cur:
                c.saveLayerAlpha(None, 105)
            draw_obj(c, i, k * 0.92)
            c.restore()
            if i not in done and not cur:
                c.restore()
        if i in done:
            c.drawCircle(x + 38, y - 38, 19, P(GREEN))
            c.drawPath(spline([(x + 29, y - 38, 1), (x + 36, y - 30, 1), (x + 48, y - 46, 1)], False), P("#04240f", 6))
        elif cur and not b.ok and after >= 0:
            c.drawCircle(x + 38, y - 38, 19, P(RED))
            for s in (-1, 1):
                c.drawLine(x + 31, y - 38 - 7 * s, x + 45, y - 38 + 7 * s, P("#ffffff", 6))
    text(c, "~ approximate values   * estimated from models", CX, 1540, 25, "#8f89b0")
    if b.kind == "new":
        stamp(c, "CRUNCH!", 660, 470, after, GOLD, 120)
    elif not b.ok:
        stamp(c, "UNBREAKABLE!" if b.kind == "last" else "SO CLOSE!" if ratio > 0.9 else "TOO STRONG!", 560, 470, after, RED, 118)


def frame_canvas(i):
    t = i / FPS
    s = skia.Surface(W, H)
    c = s.getCanvas()
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeLinear([(0, 0), (0, H)], [C("#0a0818"), C("#020208")]))
    c.drawPaint(p)
    rng = random.Random(3)
    for _ in range(46):                      # poussières lumineuses en fond
        x, y, v, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(12, 50), rng.uniform(1.5, 4)
        ell(c, x, (y - v * t) % H, r, r, P(skia.Color(150, 140, 255, 90)))
    if t < G["t_end"]:
        c.save()
        st = scene(c, t, i)
        hud(c, t, *st)
        c.restore()
    else:
        scoreboard(c, t - G["t_end"])
    for k, ln in enumerate(G["title"]):
        text(c, ln, W / 2, 215 + k * 92, 84, "#ffffff", 16, maxw=W - 110)
    return s


def draw_frame(i):
    return frame_canvas(i).toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, :3].tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bite_force.mp4")
    ap.add_argument("--title", default="Which animal can break|the last object?")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--long", action="store_true", help="version longue (62 s, 7 animaux)")
    ap.add_argument("--only", help="noms séparés par des virgules")
    ap.add_argument("--stills", help="instants en secondes, séparés par des virgules")
    z = ap.parse_args()
    animals = [a for a in ANIMALS if (a["name"] in z.only.upper().split(",") if z.only else z.long or not a.get("extra"))]
    pace = LONG if z.long else SHORT
    shows, bites, t_end = timeline(animals, z.speed, pace)
    total = t_end + pace["end"]
    args = (animals, shows, bites, t_end, z.title)
    print(f"{len(animals)} animaux, {len(bites)} morsures, {total:.1f} s")
    if z.stills:
        init(*args)
        for s in z.stills.split(","):
            frame_canvas(int(float(s) * FPS)).makeImageSnapshot().save(f"{os.path.splitext(z.out)[0]}_{s}.png")
        return
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "a.wav")
        build_audio(animals, shows, bites, t_end, total, wav)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", z.out],
                              stdin=subprocess.PIPE)
        n = int(total * FPS)
        with Pool(initializer=init, initargs=args) as pool:
            for i, d in enumerate(pool.imap(draw_frame, range(n), chunksize=4)):
                ff.stdin.write(d)
                if i % 600 == 0:
                    print(f"  image {i}/{n}", flush=True)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg a échoué.")
    print("Vidéo écrite :", z.out)


if __name__ == "__main__":
    main()
