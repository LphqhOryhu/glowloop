#!/usr/bin/env python3
"""
Duel de barrières, version 9 (épisode 8) : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle.

Les billes contre les bombes. À gauche (vert) : toujours 1000 billes, chacune enlève 1 point à la barrière.
À droite (orange) : 1 bombe, +1 à chaque rebond, et une bombe casse une barrière d'un coup. 30 barrières fines,
de plus en plus dures. La première équipe qui casse tout gagne : la simulation (duel_sim_v9.py) décide.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4

    python barrier_duel_v9.py --seed 441 --out duel_barrieres_v9.mp4
    python barrier_duel_v9.py --frames 0,0.2,10,win,last      # images PNG, sans ffmpeg
    python barrier_duel_v9.py --wav son.wav                   # son seul, sans ffmpeg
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

import duel_sim_v9 as ds

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
CX = 505.0                       # milieu des deux couloirs, décalé à gauche des boutons TikTok
COL = [(0, 255, 65), (255, 96, 0)]             # les billes en vert, les bombes en orange
HOT = [(200, 255, 212), (255, 236, 190)]       # les mêmes, chauffés à blanc
MID = [(0, 112, 30), (146, 54, 0)]            # barrières en attente
DEEP = [(0, 26, 7), (32, 12, 0)]              # partie vide de la barrière attaquée
WHITE = (240, 255, 244)
GLYPHS = "0123456789ABCDEF<>{}[]/*+=$#;"
QUESTION = "QUI CASSE TOUT EN PREMIER ?"
RULE = ["1000", "+1"]
LABEL = ["TOUJOURS 1000", "+1 BOMBE PAR REBOND"]
TEAM = ["LES BILLES", "LES BOMBES"]
UNIT = ["BILLE", "BOMBE"]
BOMB_R = 27                      # rayon d'une bombe
SLOW, SLOW_S = 0.38, 0.50        # vitesse et durée (simulée) du ralenti avant la fin
END_S = 2.6                      # victoire, puis retour à la première image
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
        res = ds.duel(seed)
        self.F = [r[0] for r in res]
        self.cnt = [r[4] for r in res]                         # nombre de billes de chaque vague
        self.win = 0 if res[0][3] <= res[1][3] else 1
        self.tw = min(res[0][3], res[1][3])
        self.margin = abs(res[0][3] - res[1][3])
        # temps simulé de chaque image : ralenti juste avant la fin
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
        rng = np.random.default_rng(seed + 5)
        self.noise = rng.uniform(-1, 1, (self.nf, 2))
        self.hits, self.breaks, self.waves, self.births, sp, self.shards = [], [], [], [], [], []
        for lane in (0, 1):
            h = res[lane][1]
            h = h[h[:, 0] <= self.tw + 1e-9]                   # on oublie ce que le perdant aurait fait après
            v = self.video(h[:, 0])
            self.hits.append(np.column_stack([v, h]))          # instant vidéo, instant simulé, x, y, vague, barrière, reste
            br = [(float(self.video(t)), x, k, n) for t, x, k, n in res[lane][2] if t <= self.tw + 1e-9]
            self.breaks.append(br)
            self.waves.append([(float(v[h[:, 3] == n][0]), n) for n in range(int(h[-1, 3]) + 1)])
            f = res[lane][0]
            self.births.append(np.sort(self.video(f[0][(f[7] == f[0]) & (f[0] <= self.tw)])))
            # étincelles des chocs, moins par bille quand il y en a beaucoup
            nb = np.array(self.cnt[lane])[h[:, 3].astype(int)]
            m = np.where(nb < 12, 8, (rng.random(len(h)) < np.minimum(1, 130 / nb)).astype(int))
            for i in np.repeat(np.arange(len(h)), m):
                a, s = -math.pi / 2 + rng.normal(0, 0.9), rng.uniform(150, 620)
                sp.append((v[i], h[i, 1], h[i, 2], math.cos(a) * s, math.sin(a) * s, rng.uniform(0.15, 0.4), rng.uniform(2.5, 5), lane))
            for tb, x, k, n in br:                             # la barrière part en morceaux
                last = lane == self.win and k == ds.NB - 1
                for _ in range(170 if last else (14, 46)[lane]):
                    a, s = -math.pi / 2 + rng.normal(0, 0.95), rng.uniform(300, 1900 if last else 900)
                    sp.append((tb, x, ds.TOP[k], math.cos(a) * s, math.sin(a) * s, rng.uniform(0.25, 1.0 if last else 0.5), rng.uniform(3, 6.5), lane))
                x0, x1, np_ = ds.LX[lane][0] + 10, ds.LX[lane][1] - 10, 9
                for j in range(np_):
                    xc = x0 + (j + 0.5) * (x1 - x0) / np_
                    push = 1 / (1 + abs(xc - x) / 130)
                    self.shards.append((tb, xc, ds.TOP[k] + ds.THICK[k] / 2, (xc - x) * rng.uniform(0.5, 1.6), -rng.uniform(80, 300) * (1 + lane) - 300 * push,
                                        rng.uniform(-9, 9), (x1 - x0) / np_ - 5, ds.THICK[k] * 0.9, rng.uniform(0.45, 0.8), lane))
        self.sp = np.array(sp).T
        self.missing = int(sum(ds.HP) - len(self.hits[0])) if self.win else ds.NB - len(self.breaks[1])

    def video(self, t):
        """instant de la vidéo où l'on voit l'instant simulé t"""
        return np.interp(t, self.ts, np.arange(self.nf) / FPS)

    def balls(self, lane, tv):
        return ds.START[lane] + int(np.searchsorted(self.births[lane], tv + 1e-6))

    def describe(self):
        out = [f"graine {self.seed} : {self.D:.2f} s, {self.nf} images, {RULE[self.win]} gagne à {self.tv_win:.2f} s, "
               f"avec {self.margin:.3f} s d'avance ; il manquait {self.missing} chocs à l'autre"]
        for lane in (0, 1):
            t = np.array([b[0] for b in self.breaks[lane]])
            out.append(f"  {RULE[lane]:>4}, barrières cassées toutes les 2 s : {[int((t < s).sum()) for s in range(2, int(self.D), 2)]}")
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
CLIMB = [0, 2, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19, 22, 24]       # l'équipe ×2 monte la gamme, une note par rebond


def build_audio(tl):
    """son stéréo de la durée exacte de la vidéo ; les queues de son reviennent au début (boucle)"""
    n = tl.nf * SR // FPS
    L, Rr, low = np.zeros(n), np.zeros(n), np.zeros(n)
    key = 220.0

    def pan(sig, t, g, p=0.0):
        add(L, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        add(Rr, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    tb = tl.tv_win
    knock, thud = noise(0.06, 60, 400, 4000, 9), sweep(170, 60, 0.35, 12, 30, 1.5)
    crunch = [noise(0.22, 18, 500 + 90 * j, 8000, 30 + j) for j in range(4)]
    for lane, p in ((0, -0.45), (1, 0.45)):
        # crépitement : suit le nombre de billes qui tapent
        bins = np.bincount((tl.hits[lane][:, 0] * 100).astype(int), minlength=int(tl.D * 100) + 2) * 100.0
        env = np.interp(np.arange(n) / SR, np.arange(len(bins)) / 100, np.convolve(bins, np.hanning(7) / 3, "same"))
        x = band(np.random.default_rng(50 + lane).standard_normal(n), 1800, 9000) * np.minimum(1, np.sqrt(env / 9000)) * 0.13
        L += x * (1.25 if lane == 0 else 0.6)
        Rr += x * (0.6 if lane == 0 else 1.25)
        for t, w in tl.waves[lane]:
            q = min(1.0, (tl.cnt[lane][w] / (1300, 8)[lane]) ** 0.4)
            if lane == 0:
                pan(pluck(key * 2 ** (PROG[(w // 4) % 4][w % 4] / 12), 0.8, 5.5), t, 0.21, p)
            else:
                f = key * 2 ** (CLIMB[min(w, 13)] / 12)
                pan(pluck(f * 2, 0.6 + 0.5 * q, 7 - 3 * q, 1.2), t, 0.13 + 0.10 * q, p)
                if w >= 6:
                    pan(pluck(f, 0.9, 4.5, 1.2), t, 0.12 * q, p)
            pan(knock, t, 0.08 + 0.18 * q, p)
            add(low, thud, t, 0.08 + 0.34 * q)
        last = -1.0
        for t, _, k, _ in tl.breaks[lane]:                     # chaque barrière cassée : un craquement et une note qui monte
            if t - last < 0.03:
                continue
            last = t
            pan(crunch[k % 4], t, 0.24, p)
            j = k * 3 // 5
            deg = (0, 3, 5, 7, 10)[j % 5] + 12 * (j // 5)
            pan(pluck(key * 2 ** (deg / 12), 0.45, 9, 1.3), t, 0.10, p)
            add(low, sweep(130, 45, 0.4, 10, 24, 1.7), t, 0.20)
            if lane == 1:                                      # explosion
                add(low, sweep(170, 34, 0.9, 5, 18, 2.4), t, 0.42)
                pan(noise(0.5, 9, 300, 9000, 90 + k % 4), t, 0.26, p)
    # nappe d'accords qui monte peu à peu
    T, seg = tl.slow_v, tl.slow_v / 8
    for k in range(8):
        x = np.arange(int(SR * seg)) / SR
        s = sum(np.sin(2 * np.pi * key / 2 * 2 ** (sm / 12) * x) + 0.4 * np.sin(2 * np.pi * key * 2 ** (sm / 12) * x) for sm in PROG[k % 4])
        add(low, s * np.minimum(1, x / 0.05) * np.minimum(1, np.maximum(0, seg - x) / 0.05), k * seg, 0.014 + 0.024 * k / 8)
    # ralenti : une montée jusqu'à la victoire
    d = tb - T - 0.06
    x = np.arange(int(SR * d)) / SR
    pan(np.sin(2 * np.pi * np.cumsum(300 + 1100 * (x / d) ** 2) / SR) * np.minimum(1, x / 0.02) * np.minimum(1, (d - x) / 0.03), T, 0.10)
    add(low, sweep(150, 34, 2.0, 1.9, 12, 2.6), tb, 0.95)
    add(L, noise(1.8, 2.4, 500, 14000, 11), tb, 0.45)
    add(Rr, noise(1.8, 2.4, 500, 14000, 12), tb, 0.45)
    for j, sm in enumerate((-12, 0, 3, 7, 12, 15, 19, 24)):
        pan(pluck(key * 2 ** (sm / 12), 2.0, 2.0, 1.5), tb + 0.07 * j, 0.17)
    for j in range(5):                                         # les barrières reviennent
        pan(pluck(key * 2 * 2 ** ((0, 3, 5, 7, 10)[j] / 12), 0.4, 9), tl.D - REFORM_S + 0.1 + 0.1 * j, 0.13)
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
    a, b = int((tb - 0.06) * SR), int(tb * SR)                 # très court silence juste avant la victoire
    st[a:b] *= np.linspace(1, 0, b - a)[:, None] ** 2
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


def draw_barrier(c, lane, k, hp, active, flash=0.0, scale=1.0):
    """barrière fine ; celle qui est attaquée devient une barre de vie qui se vide"""
    x0, x1, y, h = ds.LX[lane][0] + 10, ds.LX[lane][1] - 10, ds.TOP[k], ds.THICK[k]
    w = (x1 - x0) * scale
    r = skia.Rect.MakeXYWH((x0 + x1 - w) / 2, y, w, h)
    if active:
        c.drawRect(r, fill(DEEP[lane]))
        c.drawRect(skia.Rect.MakeXYWH(r.left(), y, w * hp / ds.HP[k], h), fill(mix(COL[lane], HOT[lane], flash)))
        c.drawRect(r, line(mix(COL[lane], HOT[lane], 0.5), 3))
    else:
        c.drawRect(r, fill(MID[lane]))


def dots(c, x, y, r, col, a=255):
    """beaucoup de billes d'un coup"""
    if len(x):
        c.drawPoints(skia.Canvas.PointMode.kPoints_PointMode, [skia.Point(float(p), float(q)) for p, q in zip(x, y)], line(col, 2 * r, a))


def draw_bombs(c, F, t, tv, show, lost):
    """bombes orange, avec une mèche qui crépite"""
    R = BOMB_R * show
    if not lost:
        for j in range(8, 0, -1):                              # traînée
            x, y, _ = ds.where(F, t - j / 70)
            dots(c, x, y - R, R * (1 - j / 10), mix((0, 0, 0), COL[1], 0.5 * (1 - j / 9)))
    x, y, born = ds.where(F, t)
    a = 110 if lost else 255
    for i, (px, py, b) in enumerate(zip(x.tolist(), (y - R).tolist(), born.tolist())):
        c.save()
        c.translate(px, py)
        c.rotate(18 * math.sin(3 * tv + 2 * i))
        fuse = skia.Path()
        fuse.moveTo(0, -R)
        fuse.quadTo(R * 0.1, -R * 1.5, R * 0.6, -R * 1.55)
        c.drawPath(fuse, line((0, 0, 0), 11))
        c.drawPath(fuse, line(HOT[1], 5, a))
        c.drawCircle(0, 0, R + 4, fill((0, 0, 0)))
        c.drawCircle(0, 0, R, fill((170, 62, 0), a))
        c.drawCircle(0, 0, R - 3, line(HOT[1] if t - b < 0.22 else COL[1], 7, a))
        if not lost:
            for m in range(6):                                 # étincelles de la mèche
                th = m * math.pi / 3 + 9 * tv + i
                L = R * (0.35 + 0.3 * abs(math.sin(37 * tv + 5 * m + i)))
                c.drawLine(R * 0.6, -R * 1.55, R * 0.6 + math.cos(th) * L, -R * 1.55 + math.sin(th) * L, line(HOT[1], 4))
        c.restore()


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
    shake, pulses, nballs = 0.0, [], []
    for lane in (0, 1):
        x0, x1 = ds.LX[lane]
        lost = ea >= 0 and lane != tl.win and ra < 0
        n = tl.balls(lane, tv) if ra < 0 else ds.START[lane]
        nballs.append(n)
        br = [(tv - t, x, k) for t, x, k, _ in tl.breaks[lane] if 0 <= tv - t + 1e-6 < 0.6]
        wv = [(tv - t, min(1.0, (tl.cnt[lane][w] / 1300) ** 0.5)) for t, w in tl.waves[lane] if 0 <= tv - t + 1e-6 < 0.6]
        pulse = min(1.0, max([math.exp(-8 * a) * q for a, q in wv] + [0.8 * math.exp(-8 * a) for a, _, _ in br] + [0.0]))
        pulses.append(pulse)
        shake = max([shake] + [12 * q * math.exp(-10 * a) for a, q in wv] + [(9, 22)[lane] * math.exp(-9 * a) for a, _, _ in br])
        c.drawRect(skia.Rect.MakeLTRB(x0, ds.Y0, x1, ds.Y1), fill((0, 0, 0)))
        # barrières
        h = tl.hits[lane]
        i = int(np.searchsorted(h[:, 0], tv + 1e-6))
        cur, hp, flash = 0, float(ds.HP[0]), 0.0
        if i:
            cur, hp = int(h[i - 1, 5]), float(h[i - 1, 6])
            flash = math.exp(-14 * (tv - h[i - 1, 0]))
            if hp == 0:
                cur, hp, flash = cur + 1, float(ds.HP[min(cur + 1, ds.NB - 1)]), 0.0
        for k in range(ds.NB):
            q = back((ra - 0.05 - 0.016 * k) / 0.3) if ra >= 0 else 0.0
            if q > 0.01:
                draw_barrier(c, lane, k, ds.HP[k], k == 0, scale=q)
            elif k >= cur:
                draw_barrier(c, lane, k, hp if k == cur else ds.HP[k], k == cur, flash)
        # billes : plus petites quand il y en a plus
        t = ts if (ea < 0 or lane == tl.win) else tl.tw
        show = 1.0
        if ra >= 0:
            t, show = tv - tl.D, back((ra - 0.4) / 0.3) if ra > 0.4 else 0.0
        r = 17.0 * n ** -0.155
        if show > 0.01:
            c.save()
            if not (ea >= 0 and lane == tl.win and ra < 0):
                c.clipRect(skia.Rect.MakeLTRB(ds.LX[0][0], ds.Y0, x1, ds.Y1))      # les billes volées traversent
            if lane == 1:
                draw_bombs(c, tl.F[1], t, tv, show, lost)
            else:
                if not lost:
                    for j in range(3 if n > 300 else 7, 0, -1):    # traînée
                        x, y, _ = ds.where(tl.F[lane], t - j / 70)
                        dots(c, x, y - r, r * (1 - j / 9), mix((0, 0, 0), COL[lane], 0.36 * (1 - j / 8)))
                x, y, born = ds.where(tl.F[lane], t)
                y = y - r
                fresh = (t - born) < 0.22                          # les nouvelles billes naissent presque blanches
                dots(c, x, y, r * show + 1.6, (0, 0, 0))
                dots(c, x[~fresh], y[~fresh], r * show, COL[lane] if n > 8 else HOT[lane], 150 if lost else 255)
                dots(c, x[fresh], y[fresh], r * show * 1.12, HOT[lane])
            c.restore()
        # points de vie de la barrière attaquée
        if ra > 0.45:
            cur, hp, flash = 0, ds.HP[0], 0.0
        if cur < ds.NB and (ra < 0 or ra > 0.45):
            text(c, str(int(hp)), (x0 + x1) / 2, ds.TOP[cur] + ds.THICK[cur] / 2, 46, HOT[lane], 1 + 0.12 * flash, outline=9)
        c.drawRect(skia.Rect.MakeLTRB(x0, ds.Y0, x1, ds.Y1), line(mix(COL[lane], HOT[lane], pulse), 6 + 5 * pulse, 110 if lost else 255))
        for a, x, k in br:                                     # onde de chaque barrière cassée
            if lane == 1 and a < 0.12:                         # éclair de l'explosion
                c.drawCircle(x, ds.TOP[k], 40 + 900 * a, fill(HOT[1], 235 * (1 - a / 0.12)))
            if a < 0.35:
                c.drawCircle(x, ds.TOP[k], 15 + (650, 1000)[lane] * a, line(HOT[lane], (9, 16)[lane] * (1 - a / 0.35)))
        if lane == 1 and wv and wv[-1][0] < 0.6 and ea < 0:    # une bombe de plus
            a = wv[-1][0]
            text(c, RULE[1], (x0 + x1) / 2, ds.TOP[min(cur, ds.NB - 1)] - 130 - 110 * a ** 0.6, 92, HOT[1], back(a / 0.1), min(1.0, (0.6 - a) / 0.15), 13)
        if ea >= 0 and lane == tl.win and ra < 0:
            _, x, k, _ = tl.breaks[lane][-1]
            for sp, wd in ((2300, 34), (1500, 24), (900, 16)):
                if ea < 0.9:
                    c.drawCircle(x, ds.TOP[k], 60 + sp * ea, line(COL[lane], wd * (1 - ea / 0.9)))
    # morceaux de barrières, étincelles
    for t, x, y, vx, vy, w, bw, bh, life, lane in tl.shards:
        a = tv - t
        if 0 <= a < life:
            q = min(1.0, 2.2 * (1 - a / life))
            c.save()
            if t < tl.tv_win - 0.01:                           # chacun garde ses débris, sauf à la victoire
                c.clipRect(skia.Rect.MakeLTRB(ds.LX[lane][0], ds.Y0, ds.LX[lane][1], ds.Y1))
            c.translate(x + vx * a, y + vy * a + 900 * a * a)
            c.rotate(math.degrees(w * a))
            c.scale(q, q)
            c.drawRect(skia.Rect.MakeXYWH(-bw / 2, -bh / 2, bw, bh), fill(mix(COL[lane], HOT[lane], math.exp(-6 * a))))
            c.restore()
    s = tl.sp
    for t, x, y, vx, vy, life, w, lane in s[:, (s[0] <= tv) & (tv - s[0] < s[5])].T.tolist():
        a = tv - t
        x, y = x + vx * a, y + vy * a + 700 * a * a
        c.drawLine(x, y, x - vx * 0.03, y - (vy + 1400 * a) * 0.03, line(HOT[int(lane)], w * (1 - a / life)))
    if ea >= 0:
        shake = max(shake, 48 * math.exp(-4 * ea))
    # halo : image réduite, seuillée, floutée, puis ajoutée
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 26, 0) * 1.7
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
    # question, règles et nombre de billes
    over = ea >= 0 and ra < 0
    if over:
        text(c, f"{TEAM[tl.win]} GAGNENT !", CX, 205, 68, HOT[tl.win], 1 + 0.2 * math.exp(-9 * ea), outline=12)
    else:
        text(c, QUESTION, CX, 198, 52, WHITE, outline=12)
    for lane in (0, 1):
        cx = sum(ds.LX[lane]) / 2
        text(c, LABEL[lane], cx, 286, (40, 36)[lane], COL[lane], outline=9)
        text(c, str(nballs[lane]), cx, 369, 88 + 3 * min(13, math.log2(nballs[lane])), mix(COL[lane], HOT[lane], pulses[lane]), 1 + 0.14 * pulses[lane], outline=10)
        text(c, UNIT[lane] + ("S" if nballs[lane] > 1 else ""), cx, 449, 36, HOT[lane], outline=8)
        if over:
            q = back((ea - 0.25) / 0.25)
            if q > 0.01 and lane == tl.win:
                text(c, "TOUT EST", cx, 850, 54, HOT[lane], q, outline=14)
                text(c, "CASSÉ", cx, 930, 80, HOT[lane], q, outline=14)
            elif q > 0.01:
                text(c, "IL MANQUAIT", cx, 850, 54, HOT[lane], q, outline=14)
                text(c, f"{tl.missing} {'CHOC' if lane == 0 else 'BOMBE'}" + ("S" if tl.missing > 1 else ""), cx, 930, 80, HOT[lane], q, outline=14)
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
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--out", default="duel_barrieres_v9.mp4")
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
