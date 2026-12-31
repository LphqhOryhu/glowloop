#!/usr/bin/env python3
"""
Duel de barrières : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle. Style terminal, sur noir.

Deux balles, les mêmes 5 barrières. À gauche (vert), chaque rebond enlève 1000. À droite (ambre), chaque
rebond enlève 2 fois plus que le précédent : 1, 2, 4, 8... La première qui casse tout gagne.
La simulation (duel_sim.py) décide du gagnant.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4

    python barrier_duel.py --seed 15566 --out duel_barrieres.mp4
    python barrier_duel.py --frames 0,0.2,10,win,last      # images PNG, sans ffmpeg
    python barrier_duel.py --wav son.wav                   # son seul, sans ffmpeg
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from multiprocessing import Pool

import numpy as np
import skia

import duel_sim as ds

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
CX = 505.0                       # milieu des deux couloirs, décalé à gauche des boutons TikTok
COL = [(0, 255, 65), (255, 170, 0)]            # +1000 en vert, ×2 en ambre
HOT = [(200, 255, 212), (255, 240, 200)]       # les mêmes, chauffés à blanc
MID = [(0, 118, 32), (142, 84, 0)]             # points de vie des barrières
DEEP = [(0, 26, 7), (30, 17, 0)]               # partie vide des barrières
WHITE = (240, 255, 244)
GLYPHS = "0123456789ABCDEF<>{}[]/*+=$#;"
QUESTION = "QUI CASSE TOUT EN PREMIER ?"
RULE = ["+1000", "×2"]
THICK = [52, 60, 68, 76, 84]     # les barrières sont de plus en plus épaisses
SLOW, SLOW_S = 0.33, 0.42        # vitesse et durée (simulée) du ralenti avant le dernier choc
END_S = 3.0                      # victoire, puis retour à la première image
REFORM_S = 0.95                  # les barrières reviennent pendant la dernière seconde
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "jetbrains-mono", "JetBrainsMono-Bold.ttf"),
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


# ---------------------------------------------------------------- chronologie
class Timeline:
    def __init__(self, seed):
        self.seed = seed
        lanes = ds.duel(seed)
        self.segs, self.hits = [l[0] for l in lanes], [l[1] for l in lanes]
        self.win = 0 if lanes[0][2] <= lanes[1][2] else 1
        self.tw = lanes[self.win][2]                           # instant simulé de la victoire
        self.margin = abs(lanes[0][2] - lanes[1][2])
        lose = self.hits[1 - self.win]
        self.missing = sum(1 for h in lose if h["first"] and h["t"] > self.tw)
        # temps simulé de chaque image : ralenti juste avant le dernier choc
        ts, t = [], 0.0
        while t < self.tw:
            ts.append(t)
            q = min(1.0, max(0.0, (t - (self.tw - SLOW_S - 0.08)) / 0.08))
            t += (1 + (SLOW - 1) * q) / FPS
        self.win_f = len(ts)
        self.nf = self.win_f + int(round(END_S * FPS))
        self.ts = np.array(ts + [self.tw + i / FPS for i in range(self.nf - len(ts))])
        self.D, self.tv_win = self.nf / FPS, self.win_f / FPS
        self.slow_v = self.video(self.tw - SLOW_S)
        for lane in (0, 1):                                    # on oublie ce que le perdant aurait fait après
            self.hits[lane] = [h for h in self.hits[lane] if h["t"] <= self.tw + 1e-9]
            for h in self.hits[lane]:
                h["v"] = self.video(h["t"])
                h["lvl"] = 0.45 if lane == 0 else 0.06 + 0.94 * (h["n"] / 13) ** 1.6      # force du choc, de 0 à 1
        rng = np.random.default_rng(seed + 5)
        self.noise = rng.uniform(-1, 1, (self.nf, 2))
        self.sparks, self.shards, self.chars = [], [], []
        for lane in (0, 1):
            for h in self.hits[lane]:
                last = h is self.hits[self.win][-1] and lane == self.win
                m = int(4 + 34 * h["lvl"] + (26 if h["broke"] else 0) + (150 if last else 0))
                for _ in range(m):
                    a = -math.pi / 2 + rng.normal(0, 0.95)
                    v = rng.uniform(200, 700 + 900 * h["lvl"]) * (1.7 if last else 1)
                    self.sparks.append((h["v"], h["x"], h["y"], math.cos(a) * v, math.sin(a) * v,
                                        rng.uniform(0.22, 0.6) * (1.8 if last else 1), rng.uniform(3, 6.5), lane))
                if h["broke"]:                                 # la barrière part en morceaux
                    x0, x1, n = ds.LX[lane][0] + 12, ds.LX[lane][1] - 12, 11
                    for j in range(n):
                        x = x0 + (j + 0.5) * (x1 - x0) / n
                        push = 1 / (1 + abs(x - h["x"]) / 130)
                        self.shards.append((h["v"], x, h["y"] + THICK[h["k"]] / 2, (x - h["x"]) * rng.uniform(0.6, 2.2),
                                            -rng.uniform(150, 420) - 420 * push, rng.uniform(-9, 9), (x1 - x0) / n - 5,
                                            THICK[h["k"]] * 0.8, rng.uniform(0.7, 1.05), lane))
                for _ in range(int((9 if h["broke"] else 0) + 5 * h["lvl"] + (40 if last else 0))):
                    a, v = -math.pi / 2 + rng.normal(0, 0.9), rng.uniform(250, 900) * (1.6 if last else 1)
                    self.chars.append((h["v"], h["x"], h["y"], math.cos(a) * v, math.sin(a) * v, rng.uniform(0.5, 1.0) * (1.5 if last else 1),
                                       GLYPHS[rng.integers(len(GLYPHS))], int(rng.integers(30, 50)), lane))

    def video(self, t):
        """instant de la vidéo où l'on voit l'instant simulé t"""
        return float(np.interp(t, self.ts, np.arange(self.nf) / FPS))

    def describe(self):
        out = [f"graine {self.seed} : {self.D:.2f} s, {self.nf} images, {RULE[self.win]} gagne à {self.tv_win:.2f} s, "
               f"avec {self.margin:.3f} s d'avance ; il manquait {self.missing} choc à l'autre"]
        for lane in (0, 1):
            out.append(f"  {RULE[lane]:>5} casse à : " + ", ".join(f"{h['v']:.2f}" for h in self.hits[lane] if h["broke"]))
        return "\n".join(out)


# ---------------------------------------------------------------- audio
def pluck(freq, dur=0.7, dec=6.0, bright=1.0):
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for m, amp, d in ((1, 1.0, 1), (2, 0.35 * bright, 1.6), (3.01, 0.16 * bright, 2.4), (5.4, 0.06 * bright, 5)):
        if freq * m < 15000:
            out += amp * np.sin(2 * np.pi * freq * m * t) * np.exp(-t * dec * d)
    return out * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.02)


def sweep(f0, f1, dur, dec, rate=26.0, drive=1.0):
    """coup grave : sinus dont la hauteur tombe de f0 à f1"""
    t = np.arange(int(SR * dur)) / SR
    f = f1 + (f0 - f1) * np.exp(-t * rate)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * dec)
    if drive > 1:
        x = np.tanh(x * drive) / math.tanh(drive)
    return x * np.minimum(1, t / 0.001) * np.minimum(1, (dur - t) / 0.03)


def band(x, lo, hi):
    sp, fr = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(sp / (1 + (lo / np.maximum(fr, 1)) ** 4) / (1 + (fr / hi) ** 4), len(x))


def noise(dur, dec, lo, hi, seed, attack=0.001):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = band(np.random.default_rng(seed).standard_normal(n), lo, hi)
    return x / np.abs(x).max() * np.exp(-t * dec) * np.minimum(1, t / attack) * np.minimum(1, (dur - t) / 0.01)


def add(buf, sig, t, g=1.0):
    """ajoute sig dans buf à l'instant t ; ce qui dépasse la fin revient au début (boucle)"""
    n, m = len(buf), len(sig)
    i = int(round(t * SR)) % n
    if i + m <= n:
        buf[i:i + m] += sig * g
    else:
        buf[i:] += sig[:n - i] * g
        buf[:m - (n - i)] += sig[n - i:] * g


def limiter(st, thr, blk=32):
    """limiteur à anticipation : baisse le volume en douceur autour des crêtes, sans jamais écrêter"""
    n = len(st)
    nb = -(-n // blk)
    env = np.concatenate([np.abs(st).max(1), np.zeros(nb * blk - n)]).reshape(nb, blk).max(1)
    m = env.copy()
    for s in range(1, 15):
        m = np.maximum(m, np.maximum(np.roll(env, s), np.roll(env, -s)))
    g = np.minimum(1.0, thr / np.maximum(m, 1e-9))
    w = np.hanning(15)[1:-1]
    gs = sum(wi * np.roll(g, j - 6) for j, wi in enumerate(w / w.sum()))
    xp = (np.arange(-1, nb + 1) + 0.5) * blk
    gi = np.interp(np.arange(n), xp, np.concatenate([gs[-1:], gs, gs[:1]]))
    return st * gi[:, None], float(gi.min()), float((gi < 0.89).mean())


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.round(st * 32767).astype("<i2").tobytes())


PROG = [(0, 3, 7, 10), (-4, 0, 3, 7), (3, 7, 10, 14), (-2, 2, 5, 10)]
CLIMB = [0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19, 22, 24]       # la balle ×2 monte la gamme, une note par rebond


def build_audio(tl):
    """son stéréo de la durée exacte de la vidéo ; les queues de son reviennent au début (boucle)"""
    n = tl.nf * SR // FPS
    L, Rr, low = np.zeros(n), np.zeros(n), np.zeros(n)
    key = 220.0

    def pan(sig, t, g, p=0.0):
        add(L, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        add(Rr, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    tb = tl.tv_win
    knock, crunch = noise(0.06, 60, 400, 4000, 9), noise(0.38, 11, 500, 7000, 10)
    thud = sweep(170, 60, 0.35, 12, 30, 1.5)
    # à gauche : toujours le même coup, sur la note grave de l'accord
    for h in tl.hits[0]:
        ch = PROG[(h["n"] // 4) % 4]
        t = h["v"]
        add(low, thud, t, 0.34)
        pan(knock, t, 0.20, -0.45)
        pan(pluck(key * 2 ** (ch[h["n"] % 4] / 12), 0.7, 6), t, 0.20, -0.45)
        if h["broke"]:
            pan(crunch, t, 0.34, -0.45)
            add(low, sweep(120, 42, 0.6, 7, 20, 1.8), t, 0.34)
    # à droite : chaque coup est plus haut, plus fort et plus lourd que le précédent
    for h in tl.hits[1]:
        t, q = h["v"], h["lvl"]
        if h["first"]:
            f = key * 2 ** (CLIMB[min(h["n"], 13)] / 12)
            pan(pluck(f * 2, 0.6 + 0.5 * q, 7 - 3 * q, 1.2), t, 0.10 + 0.13 * q, 0.45)
            if h["n"] >= 7:
                pan(pluck(f, 0.9, 4.5, 1.2), t, 0.13 * q, 0.45)
            pan(knock, t, 0.06 + 0.24 * q, 0.45)
            add(low, sweep(200 - 40 * q, 70 - 26 * q, 0.3 + 0.5 * q, 13 - 6 * q, 28, 1.3 + q), t, 0.05 + 0.50 * q)
        if h["broke"]:
            pan(crunch, t, 0.36 + 0.16 * q, 0.45)
            add(low, sweep(120, 40, 0.7, 6, 20, 2.0), t, 0.42)
    # nappe d'accords qui monte peu à peu, coupée avant le dernier choc
    T, seg = tl.slow_v, tl.slow_v / 8
    for k in range(8):
        x = np.arange(int(SR * seg)) / SR
        s = sum(np.sin(2 * np.pi * key / 2 * 2 ** (sm / 12) * x) + 0.4 * np.sin(2 * np.pi * key * 2 ** (sm / 12) * x) for sm in PROG[k % 4])
        add(low, s * np.minimum(1, x / 0.05) * np.minimum(1, np.maximum(0, seg - x) / 0.05), k * seg, 0.014 + 0.024 * k / 8)
    # ralenti : une montée, puis un bref silence
    d = tb - T - 0.36
    x = np.arange(int(SR * d)) / SR
    pan(np.sin(2 * np.pi * np.cumsum(300 + 900 * (x / d) ** 2) / SR) * np.minimum(1, x / 0.02) * np.minimum(1, (d - x) / 0.03), T, 0.10)
    # victoire
    add(low, sweep(150, 34, 2.0, 1.9, 12, 2.6), tb, 0.95)
    add(L, noise(1.8, 2.4, 500, 14000, 11), tb, 0.45)
    add(Rr, noise(1.8, 2.4, 500, 14000, 12), tb, 0.45)
    for j, sm in enumerate((-12, 0, 3, 7, 12, 15, 19, 24)):
        pan(pluck(key * 2 ** (sm / 12), 2.0, 2.0, 1.5), tb + 0.07 * j, 0.17)
    for j in range(5):                                     # les barrières reviennent
        for p in (-0.45, 0.45):
            pan(pluck(key * 2 * 2 ** ((0, 3, 5, 7, 10)[j] / 12), 0.4, 9), tl.D - REFORM_S + 0.1 + 0.1 * j, 0.09, p)
    low = np.tanh(low)
    ir_len = int(SR * 1.2)
    tt = np.arange(ir_len) / SR
    out = []
    for buf, s in ((L, 7), (Rr, 8)):
        ir = np.zeros(n)
        ir[:ir_len] = np.random.default_rng(s).standard_normal(ir_len) * np.exp(-tt * 5) * 0.022
        ir[0] = 1.0
        out.append(np.fft.irfft(np.fft.rfft(buf) * np.fft.rfft(ir), n) + low)
    st = np.stack(out, 1)
    thr = float(np.abs(st).max()) * 10 ** (-7 / 20)
    st, gmin, active = limiter(st, thr)
    st *= 0.89 / thr
    return st, {"peak": float(np.abs(st).max()), "clipped": int((np.abs(st) >= 0.999).sum()),
                "limit_db": 20 * math.log10(gmin), "limit_active": active}


# ---------------------------------------------------------------- rendu
G = {}


def C(rgb, a=255):
    return skia.Color(int(min(255, max(0, rgb[0]))), int(min(255, max(0, rgb[1]))), int(min(255, max(0, rgb[2]))), int(a))


def load_face():
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            face = skia.Typeface.MakeFromFile(f)
            if face:
                return face
    return skia.Typeface("Arial", skia.FontStyle.Bold())


def font(size):
    key = ("font", round(size, 2))
    if key not in G:
        f = skia.Font(G["face"], size)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        f.setSubpixel(True)
        f.setHinting(skia.FontHinting.kNone)
        G[key] = f
    return G[key]


def text(c, s, cx, cy, size, col=(255, 255, 255), scale=1.0, alpha=1.0, outline=0):
    """texte centré sur (cx, cy), couleur unie, agrandi autour de son centre"""
    f = font(size)
    key = ("path", s, round(size, 2))
    if key not in G:                             # le texte devient un tracé : mêmes contours sur tous les systèmes
        glyphs = f.textToGlyphs(s)
        path, x = skia.Path(), 0.0
        for gid, adv in zip(glyphs, f.getWidths(glyphs)):
            gp = f.getPath(gid)
            if gp is not None:
                path.addPath(gp, x, 0)
            x += adv
        G[key] = (path, x, f.getMetrics().fCapHeight)
    path, w, cap = G[key]
    c.save()
    c.translate(cx, cy)
    c.scale(scale, scale)
    c.translate(-w / 2, cap / 2)
    if outline > 0:
        c.drawPath(path, line((0, 0, 0), outline * 2))
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
    c.restore()
    return w * scale


def fill(col, a=255, **kw):
    return skia.Paint(AntiAlias=True, Color=C(col, a), **kw)


def line(col, w, a=255, **kw):
    return skia.Paint(AntiAlias=True, Color=C(col, a), Style=skia.Paint.kStroke_Style, StrokeWidth=w,
                      StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, **kw)


def mix(a, b, q):
    return [x + (y - x) * q for x, y in zip(a, b)]


def back(x):
    x = min(1.0, max(0.0, x))
    return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2


def init(seed):
    G.clear()
    G.update(tl=Timeline(seed), face=load_face())
    rng = np.random.default_rng(7)
    G["rain"] = [(20 + 43.5 * j + rng.uniform(-6, 6), rng.uniform(0, 1), int(rng.integers(2, 6)), int(rng.integers(9, 20)),
                  rng.integers(0, len(GLYPHS), 64)) for j in range(25)]
    G["cracks"] = []                                           # fissures : zigzags qui partent du haut de chaque barrière
    for k in range(5):
        zs = []
        for _ in range(9):
            pts, x, y = [(0.0, 0.0)], 0.0, 0.0
            while y < 1:
                x, y = x + rng.uniform(-24, 24), min(1.0, y + rng.uniform(0.18, 0.4))
                pts.append((x, y))
            zs.append((rng.uniform(0.06, 0.94), pts))
        G["cracks"].append(zs)
    G["scene"], G["out"] = np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 4), np.uint8)
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.12 * np.exp(-2 * np.pi ** 2 * 2.2 ** 2 * f2) + 0.12 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]


def draw_rain(c, tv, D):
    """pluie de caractères en fond, très sombre ; chaque colonne fait un nombre entier de tours par boucle"""
    step, span, f = 46.0, 1920 + 46.0 * 22, font(34)
    for x, ph, turns, n, glyphs in G["rain"]:
        head = ((ph + turns * tv / D) % 1.0) * span
        row = int(head // step)
        for j in range(n):
            y = (row - j) * step
            if -10 < y < H + 40:
                q = (1 - j / n) ** 1.3
                c.drawString(GLYPHS[glyphs[(row - j) % 64]], x - 10, y, f, fill(COL[x > CX], 90 if j == 0 else 46 * q))


def draw_barrier(c, lane, k, hp, kick=0.0, flash=0.0, scale=1.0):
    """barrière = barre de vie : la partie pleine se vide, les fissures se multiplient"""
    x0, x1 = ds.LX[lane][0] + 12, ds.LX[lane][1] - 12
    y, h, full = ds.TOP[k], THICK[k], ds.HP[k]
    q = hp / full
    c.save()
    c.translate((x0 + x1) / 2, y + h / 2 + kick)
    c.scale(scale, scale)
    w = x1 - x0
    r = skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h)
    c.drawRect(r, fill(DEEP[lane]))
    c.drawRect(skia.Rect.MakeXYWH(-w / 2, -h / 2, w * q, h), fill(mix(MID[lane], HOT[lane], 0.75 * flash)))
    nb = 0 if q > 0.995 else min(9, 1 + int((1 - q) * 9))
    for u, pts in G["cracks"][k][:nb]:
        p = skia.Path()
        for i, (px, py) in enumerate(pts):
            (p.lineTo if i else p.moveTo)(-w / 2 + u * w + px, -h / 2 + py * h)
        c.drawPath(p, line((0, 0, 0), 7))
    c.drawRect(r, line(mix(COL[lane], HOT[lane], flash), 6))
    c.restore()
    text(c, str(int(math.ceil(hp))), (x0 + x1) / 2, y + h / 2 + kick, 42 + 3 * k, HOT[lane], scale * (1 + 0.16 * flash), outline=8)


def frame(f):
    """dessine l'image f et renvoie le tableau BGRA (H, W, 4)"""
    tl = G["tl"]
    f = int(f) % tl.nf
    tv, ts = f / FPS, float(tl.ts[f])
    ea = tv - tl.tv_win                                        # temps depuis la victoire
    ra = tv - (tl.D - REFORM_S)                                # temps depuis le début du retour
    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = (0, 0, 0, 255)
    draw_rain(c, tv, tl.D)
    shake, state = 0.0, []
    for lane in (0, 1):
        x0, x1 = ds.LX[lane]
        done = [h for h in tl.hits[lane] if h["v"] <= tv + 1e-6]
        recent = [(tv - h["v"], h) for h in done if tv - h["v"] < 0.9]
        lost = ea >= 0 and lane != tl.win
        pulse = max([math.exp(-8 * a) * (1.0 if h["broke"] else h["lvl"]) for a, h in recent] + [0.0])
        shake = max([shake] + [(5 + 16 * h["lvl"] if h["broke"] else 11 * h["lvl"]) * math.exp(-10 * a) for a, h in recent])
        state.append((done, recent, pulse))
        c.drawRect(skia.Rect.MakeLTRB(x0, ds.Y0, x1, ds.Y1), fill((0, 0, 0)))
        c.drawRect(skia.Rect.MakeLTRB(x0, ds.Y0, x1, ds.Y1), line(mix(COL[lane], HOT[lane], pulse), 6 + 5 * pulse, 110 if lost and ra < 0 else 255))
        # barrières
        for k in range(5):
            if ra >= 0:                                        # elles reviennent, de haut en bas
                q = back((ra - 0.08 - 0.1 * k) / 0.32)
                if q > 0.01:
                    draw_barrier(c, lane, k, ds.HP[k], scale=q)
                    continue
            mine = [h for h in done if h["k"] == k]
            if mine and mine[-1]["broke"]:
                continue
            hp, kick, flash = float(ds.HP[k]), 0.0, 0.0
            if mine:
                a, h = tv - mine[-1]["v"], mine[-1]
                hp = h["left"] + h["dmg"] * max(0.0, 1 - a / 0.14)
                kick = 15 * h["lvl"] * math.exp(-11 * a) * math.cos(28 * a)
                flash = math.exp(-9 * a) * min(1.0, 0.25 + h["lvl"])
            draw_barrier(c, lane, k, hp, kick, flash)
    # morceaux de barrières, étincelles, caractères
    for t, x, y, vx, vy, w, bw, bh, life, lane in tl.shards:
        a = tv - t
        if 0 <= a < life:
            q = min(1.0, 2.2 * (1 - a / life))
            c.save()
            if t < tl.slow_v:                                  # chacun garde ses débris, sauf au dernier choc
                c.clipRect(skia.Rect.MakeLTRB(ds.LX[lane][0], ds.Y0, ds.LX[lane][1], ds.Y1))
            c.translate(x + vx * a, y + vy * a + 900 * a * a)
            c.rotate(math.degrees(w * a))
            c.scale(q, q)
            r = skia.Rect.MakeXYWH(-bw / 2, -bh / 2, bw, bh)
            c.drawRect(r, fill(mix(MID[lane], HOT[lane], math.exp(-7 * a))))
            c.drawRect(r, line(COL[lane], 5))
            c.restore()
    for t, x, y, vx, vy, life, w, lane in tl.sparks:
        a = tv - t
        if 0 <= a < life:
            q = 1 - a / life
            x, y = x + vx * a, y + vy * a + 700 * a * a
            c.drawLine(x, y, x - vx * 0.03, y - (vy + 1400 * a) * 0.03, line(HOT[lane], w * q))
    for t, x, y, vx, vy, life, ch, size, lane in tl.chars:
        a = tv - t
        if 0 <= a < life:
            c.drawString(ch, x + vx * a - size * 0.3, y + vy * a + 600 * a * a, font(size), fill(COL[lane], 255 * min(1.0, 2 - 2 * a / life)))
    # ondes, balles, dégâts affichés
    for lane in (0, 1):
        done, recent, _ = state[lane]
        for a, h in recent:
            big = h["broke"]
            life = 0.5 if big else 0.18 + 0.3 * h["lvl"]
            if a < life:
                q = 1 - a / life
                c.drawCircle(h["x"], h["y"], 22 + (850 if big else 250 + 500 * h["lvl"]) * a, line(HOT[lane], (12 if big else 4 + 8 * h["lvl"]) * q))
        if ea >= 0 and lane == tl.win and ra < 0:
            for sp, wd in ((2300, 34), (1500, 24), (900, 16)):
                q = 1 - ea / 0.9
                if q > 0:
                    h = tl.hits[lane][-1]
                    c.drawCircle(h["x"], h["y"], 60 + sp * ea, line(COL[lane], wd * q))
        show = 1.0 if ra < 0 else back((ra - 0.3) / 0.3)
        tb = ts if ea < 0 else tl.tw if lane != tl.win else ts
        if ra >= 0:
            tb = tv - tl.D                                     # retour exact à la première image
            if ra < 0.3:
                show = 0.0
        if show > 0.01:
            pts = [ds.where(tl.segs[lane], lane, tb - j / 120) for j in range(15)]
            n = pts[0][2]
            r = ds.radius(lane, n) * show
            if pts[0][1] < H + 300:
                if not (ea >= 0 and lane != tl.win) and ra < 0:
                    for j in range(14, 0, -1):                 # traînée
                        x, y, _ = pts[j]
                        c.drawCircle(x, y - r, r * (1 - j / 16), fill(mix((0, 0, 0), COL[lane], 0.42 * (1 - j / 15))))
                x, y, _ = pts[0]
                c.drawCircle(x, y - r, r + 5, fill((0, 0, 0)))
                c.drawCircle(x, y - r, r, fill(HOT[lane]))
                c.drawCircle(x, y - r, r - 3, line(COL[lane], 6))
        for a, h in recent:
            if a < 0.75 and ea < 0.2:
                size = 50 if lane == 0 else 38 + 3.2 * h["n"]
                x = min(max(h["x"], ds.LX[lane][0] + 110), ds.LX[lane][1] - 110)
                if h["first"]:
                    text(c, f"-{ds.power(lane, h['n'])}", x, h["y"] - 62 - 120 * a ** 0.6, size, HOT[lane], back(a / 0.1), min(1.0, (0.75 - a) / 0.2), 9)
    if ea >= 0:
        shake = max(shake, 48 * math.exp(-4 * ea))
    # halo : image réduite, seuillée, floutée, puis ajoutée
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 26, 0) * 1.9
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    glow = np.clip(glow, 0, 255).astype(np.uint8)
    im = skia.Image.fromarray(np.concatenate([glow, np.full((H // 4, W // 4, 1), 255, np.uint8)], 2).copy(), colorType=skia.kBGRA_8888_ColorType)
    c.drawImageRect(im, skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(BlendMode=skia.BlendMode.kLighten))
    # tremblement : la scène se décale, pas les textes du haut
    out, c = G["out"], G["s_out"].getCanvas()
    ox, oy = (float(v) * shake for v in tl.noise[f])
    m = 1 + 2 * shake / W
    c.save()
    c.translate(W / 2 + ox, H / 2 + oy)
    c.scale(m, m)
    c.translate(-W / 2, -H / 2)
    c.drawImage(skia.Image.fromarray(scene, colorType=skia.kBGRA_8888_ColorType), 0, 0)
    c.restore()
    if 0 <= ea < 0.3:                                          # parasite : des bandes se décalent à la victoire
        rng = np.random.default_rng(f // 2)
        for _ in range(int(12 * (1 - ea / 0.3))):
            y, h = int(rng.integers(480, 1540)), int(rng.integers(10, 64))
            out[y:y + h] = np.roll(out[y:y + h], int(rng.uniform(-90, 90)), 1)
    # question, règles et force du prochain rebond
    over = ea >= 0 and ra < 0
    if over:
        text(c, f"{RULE[tl.win]} GAGNE !", CX, 212, 92, HOT[tl.win], 1 + 0.5 * math.exp(-9 * ea), outline=12)
    else:
        text(c, QUESTION, CX, 205, 52, WHITE, outline=12)
    for lane in (0, 1):
        done, recent, pulse = state[lane]
        cx = sum(ds.LX[lane]) / 2
        n = sum(h["first"] for h in done)
        if lane == tl.win and tv >= tl.hits[lane][-1]["v"] - 0.5:
            n = tl.hits[lane][-1]["n"]                         # la force du dernier choc reste affichée
        if ra >= 0:
            n = 0
        text(c, f"{RULE[lane]} PAR REBOND", cx, 302, 40, COL[lane], outline=9)
        size = 128 if lane == 0 else 88 + 4.2 * min(n, 13)
        text(c, str(ds.power(lane, n)), cx, 402, size, mix(COL[lane], HOT[lane], pulse), 1 + 0.16 * pulse, outline=10)
        if over:
            q = back((ea - 0.25) / 0.25)
            if q > 0.01 and lane == tl.win:
                text(c, "TOUT EST", cx, 1000, 54, HOT[lane], q, outline=14)
                text(c, "CASSÉ", cx, 1080, 80, HOT[lane], q, outline=14)
            elif q > 0.01:
                text(c, "IL MANQUAIT", cx, 1000, 54, HOT[lane], q, outline=14)
                text(c, f"{tl.missing} REBOND" + ("S" if tl.missing > 1 else ""), cx, 1080, 80, HOT[lane], q, outline=14)
    return out


def frame_bytes(f):
    return frame(f).tobytes()


def save_png(arr, path):
    data = skia.Image.fromarray(arr, colorType=skia.kBGRA_8888_ColorType).encodeToData()
    with open(path, "wb") as fh:
        fh.write(bytes(data))


# ---------------------------------------------------------------- programme
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=15566)
    ap.add_argument("--out", default="duel_barrieres.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None, help="images PNG sans ffmpeg : secondes séparées par des virgules, win ou last")
    ap.add_argument("--frames-dir", default="frames")
    ap.add_argument("--wav", default=None, help="son seul en WAV, sans ffmpeg")
    a = ap.parse_args()
    init(a.seed)
    tl = G["tl"]
    print(tl.describe(), flush=True)
    if a.wav:
        st, info = build_audio(tl)
        write_wav(a.wav, st)
        print(f"Son écrit : {a.wav} ({len(st) / SR:.3f} s), crête {20 * math.log10(info['peak']):.2f} dB, {info['clipped']} échantillon saturé, "
              f"limiteur {info['limit_db']:.1f} dB au plus, actif {100 * info['limit_active']:.1f} % du temps")
        for s in range(0, int(tl.D), 3):
            print(f"  {s:2d} s : {20 * math.log10(math.sqrt(float(np.mean(st[s * SR:(s + 3) * SR] ** 2)))):.1f} dB", end="")
        print()
    if a.frames:
        os.makedirs(a.frames_dir, exist_ok=True)
        for tok in a.frames.split(","):
            tok = tok.strip()
            f = tl.nf - 1 if tok == "last" else tl.win_f + 5 if tok == "win" else int(round(float(tok) * FPS))
            path = os.path.join(a.frames_dir, f"{f % tl.nf:05d}.png")
            save_png(frame(f), path)
            print("Image écrite :", path, flush=True)
    if a.wav or a.frames:
        return
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg est introuvable : utiliser --frames (images PNG) et --wav (son).")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        st, info = build_audio(tl)
        write_wav(wav, st)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast" if a.preview else "medium",
             "-crf", "24" if a.preview else "18", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out],
            stdin=subprocess.PIPE)
        jobs = a.jobs or max(1, min(8, (os.cpu_count() or 2) - 1))
        if jobs > 1:
            with Pool(jobs, initializer=init, initargs=(a.seed,)) as pool:
                for i, d in enumerate(pool.imap(frame_bytes, range(tl.nf), chunksize=4)):
                    ff.stdin.write(d)
                    if i % 300 == 0:
                        print(f"  image {i}/{tl.nf}", flush=True)
        else:
            for i in range(tl.nf):
                ff.stdin.write(frame_bytes(i))
                if i % 300 == 0:
                    print(f"  image {i}/{tl.nf}", flush=True)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg a échoué.")
    print(f"Vidéo écrite : {a.out} ({tl.D:.2f} s, graine {a.seed})")


if __name__ == "__main__":
    main()
