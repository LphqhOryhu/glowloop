#!/usr/bin/env python3
"""
Ball Grinder : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle.

Deux mâchoires en parts de cercle tournent dans le même sens et se percutent. Chaque bille
prise entre elles se casse en deux billes d'une nouvelle couleur (une couleur par génération).
À 1 000 billes, tout explose, puis l'arène se reforme et la vidéo reprend à la première image.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
La simulation de la graine 21 est fournie (sim_21.npz) : la vidéo est la même partout.
Une autre graine est calculée au premier lancement (environ 10 s), puis gardée.

    python ball_grinder.py --seed 21 --out ball_grinder.mp4
    python ball_grinder.py --frames 0,0.5,10,boom,last      # images PNG, sans ffmpeg
    python ball_grinder.py --wav son.wav                    # son seul, sans ffmpeg
"""
import argparse
import colorsys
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

import grinder_sim as gs

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
CX, CY, R, RB = 510.0, 1010.0, gs.R, gs.RB
SLOW_F = 24                      # images de ralenti entre la 1000e bille et l'explosion
END_S = 2.3                      # explosion, puis retour à la première image
REFORM_S = 1.0                   # l'arène se reforme pendant la dernière seconde
BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
GOLD, HOT = (255, 215, 90), (255, 244, 214)
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]



def hsv(h, s=0.72, v=1.0):
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v)) * 255


# une couleur par génération : deux générations voisines n'ont jamais des teintes proches
GEN_RGB = np.array([(255, 255, 255), (60, 220, 255), (255, 85, 190), (125, 80, 255), (255, 145, 30), (50, 120, 255),
                    (255, 225, 50), (255, 50, 60), (50, 220, 95), (225, 80, 255), (120, 255, 225), (255, 190, 160),
                    (175, 200, 255), (200, 255, 120)] + [(255, 255, 255)] * 6, float)


def mix(a, b, q):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * q


# ---------------------------------------------------------------- chronologie
class Timeline:
    def __init__(self, seed):
        self.seed = seed
        path = os.path.join(HERE, f"sim_{seed}.npz")
        if not os.path.exists(path):
            print("Simulation...", flush=True)
            fr, br, full = gs.simulate(seed)
            if full is None:
                sys.exit("Cette graine n'atteint pas la limite : en essayer une autre.")
            np.savez_compressed(path, n=np.array([len(p) for p, _, _ in fr]), full=full, br=br,
                                pos=np.concatenate([np.round(p * 16).astype(np.int16) for p, _, _ in fr]),
                                gen=np.concatenate([g.astype(np.uint8) for _, g, _ in fr]),
                                ids=np.concatenate([i.astype(np.int32) for _, _, i in fr]))
        z = np.load(path)
        self.n, self.full, self.br = z["n"], int(z["full"]), z["br"]
        self.off = np.concatenate([[0], np.cumsum(self.n)])
        self.pos, self.gen, self.ids = z["pos"] / 16.0, z["gen"].astype(int), z["ids"]
        self.ns = len(self.n)                                  # images simulées
        self.boom_f = self.full + SLOW_F
        self.boom = self.boom_f / FPS
        self.nf = self.boom_f + int(round(END_S * FPS))
        self.D = self.nf / FPS
        self.born = np.full(self.ids.max() + 1, -9.0)          # instant de naissance de chaque bille
        seen = np.zeros(len(self.born), bool)
        for f in range(self.ns):
            i = self.ids[self.off[f]:self.off[f + 1]]
            new = i[~seen[i]]
            seen[new] = True
            self.born[new] = f / FPS if f else -9.0
        self.kmax = int(self.br[:, 4].max())
        self.claps = []                                        # (instant, billes cassées)
        for k in range(self.kmax + 1):
            t = gs.clap_time(k)
            if t < self.full / FPS:
                self.claps.append((t, int((self.br[:, 4] == k).sum())))
        g = np.array([self.gen[self.off[f]:self.off[f + 1]].max() for f in range(self.ns)])
        self.ngen = int(g.max()) + 1
        self.unlock = [float(np.argmax(g >= j)) / FPS for j in range(self.ngen)]
        rng = np.random.default_rng(seed + 77)
        # étincelles de chaque bille cassée
        per = np.bincount(self.br[:, 4].astype(int))           # environ 200 étincelles par choc au plus
        want = np.minimum(14, 200 / per[self.br[:, 4].astype(int)])
        rep = np.floor(want + rng.random(len(want))).astype(int)
        ix = np.repeat(np.arange(len(self.br)), rep)
        m = len(ix)
        th = np.arctan2(self.br[ix, 2], self.br[ix, 1]) + rng.normal(0, 0.55, m)
        v = rng.uniform(250, 1500, m)
        self.sp = dict(t=self.br[ix, 0], x=self.br[ix, 1], y=self.br[ix, 2], vx=np.cos(th) * v, vy=np.sin(th) * v,
                       life=rng.uniform(0.18, 0.5, m), w=rng.uniform(2.5, 5.5, m),
                       rgb=GEN_RGB[self.br[ix, 3].astype(int)] * 0.6 + 102)
        # fissures de la paroi : une de plus à chaque palier
        self.cracks = []
        for j, th0 in enumerate(rng.permutation(np.linspace(math.pi * 0.72, math.pi * 2.28, 11))):
            pts, th, rr = [], th0, R + 2
            for _ in range(6):
                pts.append((math.cos(th) * rr, math.sin(th) * rr))
                rr += rng.uniform(9, 17)
                th += rng.uniform(-0.045, 0.045)
            self.cracks.append((int(300 + 65 * j), pts))
        # explosion : billes, morceaux de paroi et de mâchoires
        p = self.at(self.ns - 1)[0]
        d = p / np.maximum(np.hypot(p[:, 0], p[:, 1]), 1)[:, None]
        self.ex_v = d * rng.uniform(500, 3300, len(p))[:, None] + rng.normal(0, 260, (len(p), 2))
        self.sh_v, self.sh_w = rng.uniform(900, 2400, 80), rng.uniform(-9, 9, 80)
        self.noise = rng.uniform(-1, 1, (self.nf, 2))

    def at(self, f):
        s = slice(self.off[f], self.off[f + 1])
        return self.pos[s], self.gen[s], self.ids[s]

    def sim_time(self, f):
        """instant de la simulation montré par l'image f (ralenti juste avant l'explosion)"""
        if f <= self.full:
            return f / FPS
        q = min(1.0, (f - self.full) / SLOW_F)
        return (self.full + q * (self.ns - 1 - self.full)) / FPS

    def count(self, f):
        return min(gs.LIMIT, int(self.n[min(f, self.ns - 1)]))

    def describe(self):
        c = [self.count(int(math.ceil(t * FPS)) + 1) for t, _ in self.claps]
        return (f"graine {self.seed} : {self.D:.2f} s, {self.nf} images, {self.ngen} générations, explosion à {self.boom:.2f} s\n"
                f"  billes après chaque choc : {c}\n  chocs (s) : {[round(t, 2) for t, _ in self.claps]}")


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
PENTA = [0, 3, 5, 7, 10]


def build_audio(tl):
    """son stéréo de la durée exacte de la vidéo ; les queues de son reviennent au début (boucle)"""
    n = tl.nf * SR // FPS
    L, Rr, low = np.zeros(n), np.zeros(n), np.zeros(n)
    key = 220.0

    def pan(sig, t, g, x=0.0):
        p = max(-1.0, min(1.0, x / R)) * 0.5
        add(L, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        add(Rr, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    # souffle de la mâchoire : suit sa vitesse, donc monte jusqu'au choc
    tf = np.arange(tl.nf) / FPS
    env = np.zeros(tl.nf)
    for f in range(tl.nf):
        if f <= tl.full:
            t = f / FPS
        elif f > tl.nf - int(REFORM_S * FPS):
            t = (f - tl.nf) / FPS
        else:
            continue
        env[f] = max(0.0, gs.aperture(t - 0.008)[0] - gs.aperture(t + 0.008)[0]) / 0.016 / 6.0
    env = np.clip(env, 0, 1.3) ** 1.6
    e = np.interp(np.arange(n) / SR, tf, env, period=tl.D)
    for buf, s in ((L, 1), (Rr, 2)):
        nz = np.random.default_rng(s).standard_normal(n)
        buf += band(nz, 250, 900) * e * 0.16 + band(nz, 1500, 5000) * e ** 2 * 0.07
    thud, knock = sweep(170, 48, 0.55, 8, 26, 1.8), noise(0.09, 45, 350, 2600, 9)
    metal = sum(pluck(f, 0.5, 9, 1.2) * a for f, a in ((523, 0.5), (784, 0.35), (1319, 0.2)))
    for k, (t, nb) in enumerate(tl.claps):
        p = max(0.3 if k == 0 else 0.0, k / len(tl.claps))
        ch = PROG[k % 4]
        add(low, thud, t, 0.42 + 0.22 * p)
        pan(knock, t, 0.30 + 0.12 * p)
        pan(metal, t, 0.05)
        pan(noise(0.10 + 0.22 * p, 26 - 12 * p, 900, 9000, 60 + k), t - 0.03, 0.08 + 0.20 * p)
        pan(pluck(key / 2 * 2 ** (ch[0] / 12), 1.9, 1.8), t, 0.24)
        for sm in ch[1:]:
            pan(pluck(key * 2 ** (sm / 12), 1.7, 2.4), t, 0.055 + 0.03 * p)
        # une note par bille cassée (16 au plus), de plus en plus aiguë avec la génération
        b = tl.br[tl.br[:, 4] == k]
        b = b[np.linspace(0, len(b) - 1, min(16, len(b))).astype(int)] if len(b) else b
        for j, q in enumerate(b[np.argsort(b[:, 3], kind="stable")] if len(b) else []):
            deg = int(q[3]) + j % 5
            f = key * 2 * 2 ** ((PENTA[deg % 5] + 12 * min(2, deg // 5)) / 12)
            pan(pluck(f, 0.55, 7, 1.2), t + 0.045 * j, 0.15 * 0.96 ** j, 0.7 * R * math.sin(j * 2.1))
    # nappe grave qui s'épaissit avec le nombre de billes
    bounds = [0.0] + [t for t, _ in tl.claps] + [tl.full / FPS]
    for k in range(len(bounds) - 1):
        t0, T = bounds[k], bounds[k + 1] - bounds[k]
        tt = np.arange(int(SR * T)) / SR
        ch = PROG[(k - 1) % 4]
        s = sum(np.sin(2 * np.pi * key / 2 * 2 ** (sm / 12) * tt) + 0.4 * np.sin(2 * np.pi * key * 2 ** (sm / 12) * tt) for sm in ch)
        add(low, s * np.minimum(1, tt / 0.05) * np.minimum(1, (T - tt) / 0.05), t0, 0.010 + 0.022 * k / len(bounds))
    # la 1000e bille : montée brève, silence, explosion
    tb, tf0 = tl.boom, tl.full / FPS
    T = SLOW_F / FPS - 0.08
    tt = np.arange(int(SR * T)) / SR
    pan(np.sin(2 * np.pi * np.cumsum(500 + 1500 * (tt / T) ** 2) / SR) * np.minimum(1, tt / 0.01) * np.minimum(1, (T - tt) / 0.02), tf0, 0.12)
    add(low, sweep(150, 34, 2.0, 1.9, 12, 2.6), tb, 0.95)
    add(L, noise(1.8, 2.4, 500, 14000, 11), tb, 0.55)
    add(Rr, noise(1.8, 2.4, 500, 14000, 12), tb, 0.55)
    for j, sm in enumerate((-12, 0, 7, 12, 15, 19, 24)):
        pan(pluck(key * 2 ** (sm / 12), 2.4, 1.8, 1.5), tb + 0.004 * j, 0.15)
    rng = np.random.default_rng(3)
    for j in range(26):                                        # retombée de billes
        a = 0.12 + 1.3 * (j / 26) ** 1.3
        pan(pluck(key * 4 * 2 ** ((PENTA[rng.integers(5)] + 12 * rng.integers(2)) / 12), 0.4, 10), tb + a, 0.09 * (1 - j / 30), rng.uniform(-R, R))
    for j in range(8):                                     # les billes blanches reviennent
        pan(pluck(key * 2 * 2 ** ((PENTA[j % 5] + 12 * (j // 5)) / 12), 0.5, 8), tl.D - REFORM_S + 0.2 + 0.06 * j, 0.13)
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
    a, b = int((tb - 0.08) * SR), int(tb * SR)
    st[a:b] *= np.linspace(1, 0, b - a)[:, None] ** 3
    thr = float(np.abs(st).max()) * 10 ** (-5 / 20)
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


def text(c, s, cx, cy, size, col=(255, 255, 255), outline=7, scale=1.0, alpha=1.0):
    """texte centré sur (cx, cy), contour noir, agrandi autour de son centre"""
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
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C((0, 0, 0), 255 * alpha), Style=skia.Paint.kStroke_Style,
                                StrokeWidth=outline * 2, StrokeJoin=skia.Paint.kRound_Join))
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
    c.restore()
    return w * scale


def init(seed, title):
    G.clear()
    G.update(tl=Timeline(seed), face=load_face(), title=title.split("|"))
    ys, xs = np.mgrid[0:H, 0:W]
    q = (ys / H)[:, :, None]
    bg = np.array(BG_TOP)[None, None, :] * (1 - q) + np.array(BG_BOT)[None, None, :] * q
    G["bg"] = np.concatenate([np.round(bg[:, :, ::-1]), np.full((H, W, 1), 255.0)], 2).astype(np.uint8)
    qy, qx = np.mgrid[0:H // 4, 0:W // 4] * 4 + 2
    G["amb"] = np.exp(-(((qx - CX) / 560) ** 2 + ((qy - CY) / 640) ** 2))[:, :, None]
    G["scene"], G["out"] = np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 4), np.uint8)
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.34 * np.exp(-2 * np.pi ** 2 * 2.2 ** 2 * f2) + 0.30 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]


def fill(col, a=255, **kw):
    return skia.Paint(AntiAlias=True, Color=C(col, a), **kw)


def line(col, w, a=255, **kw):
    return skia.Paint(AntiAlias=True, Color=C(col, a), Style=skia.Paint.kStroke_Style, StrokeWidth=w,
                      StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, **kw)


def sector(a, half, r0, r1):
    """part de cercle centrée sur l'angle a, entre les rayons r0 et r1"""
    d = math.degrees
    p = skia.Path()
    if r0 < 1:
        p.moveTo(0, 0)
    else:
        p.arcTo(skia.Rect.MakeLTRB(-r0, -r0, r0, r0), d(a + half), -d(2 * half), True)
    p.arcTo(skia.Rect.MakeLTRB(-r1, -r1, r1, r1), d(a - half), d(2 * half), False)
    p.close()
    return p


def blade_paint(alpha=255):
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial((0, 0), RB, [C((44, 38, 92), alpha), C((104, 92, 190), alpha)]))
    return p


def draw_blade(c, a, scale=1.0, hot=0.0, face=0):
    """face : +1 ou -1, côté qui va écraser ; hot : de 0 à 1 quand le choc approche"""
    c.save()
    c.scale(scale, scale)
    path = sector(a, gs.HALF - 0.008, 0, RB - 3)
    c.drawPath(path, blade_paint())
    c.drawPath(path, line((205, 196, 255), 6))
    if hot > 0:
        b = a + face * (gs.HALF - 0.012)
        c.drawLine(0, 0, math.cos(b) * (RB - 5), math.sin(b) * (RB - 5), line(mix((205, 196, 255), (255, 190, 70), hot), 6 + 7 * hot))
    c.restore()


def ring_color(cnt):
    q = np.clip(math.log(cnt / gs.N0) / math.log(gs.LIMIT / gs.N0), 0, 1)
    return mix((225, 225, 245), (255, 190, 70), q / 0.7) if q < 0.7 else mix((255, 190, 70), (255, 50, 40), (q - 0.7) / 0.3)


def draw_balls(c, P, g, born, t, V=None):
    r = gs.RAD[g]
    age = t - born
    fl = np.clip(1 - age / 0.20, 0, 1)
    rgb = GEN_RGB[g] + (255 - GEN_RGB[g]) * (0.55 * fl)[:, None]
    if V is not None:                                          # traînée des billes rapides
        for j in np.nonzero(np.hypot(V[:, 0], V[:, 1]) > 9)[0].tolist():
            k = 2.2 * min(1.0, 22 / math.hypot(V[j, 0], V[j, 1]))
            x, y, vx, vy = P[j, 0], P[j, 1], V[j, 0] * k, V[j, 1] * k
            c.drawLine(float(x), float(y), float(x - vx), float(y - vy), line(GEN_RGB[g[j]], float(r[j]) * 1.3, 90))
    edge = GEN_RGB[g] * 0.45
    for x, y, rr, col, ed in zip(P[:, 0].tolist(), P[:, 1].tolist(), (r - 0.5).tolist(), rgb.tolist(), edge.tolist()):
        c.drawCircle(x, y, rr, fill(ed))
        c.drawCircle(x, y, rr - max(1.4, rr * 0.10), fill(col))
        c.drawCircle(x - rr * 0.30, y - rr * 0.34, rr * 0.24, fill((255, 255, 255), 170))


def frame(f):
    """dessine l'image f et renvoie le tableau BGRA (H, W, 4)"""
    tl = G["tl"]
    f = int(f) % tl.nf
    tv, ts = f / FPS, tl.sim_time(f)
    ea = tv - tl.boom                                          # temps depuis l'explosion
    ra = tv - (tl.D - REFORM_S)                                # temps depuis le début de la reformation
    cnt = tl.count(f)
    heat = cnt / gs.LIMIT
    rc = ring_color(cnt) if ea < 0 else ring_color(gs.N0)
    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    shake, flash = 0.0, 0.0
    c.save()
    c.translate(CX, CY)
    last = [(tv - t, nb) for t, nb in tl.claps if t <= tv and tv - t < 1.0]
    if ea < 0:
        slow = max(0, f - tl.full) / SLOW_F                    # tension avant l'explosion
        shake = 26 * slow + (2.2 * max(0, heat - 0.45) / 0.55)
        pulse = 0.0
        for a, nb in last:
            power = 0.35 + 0.65 * min(1, math.log(nb + 1) / math.log(300))
            shake = max(shake, 20 * power * math.exp(-9 * a))
            pulse = math.exp(-7 * a) * power
            flash = max(flash, 0.10 * power * math.exp(-12 * a))
        rs = 1 + 0.018 * pulse + 0.035 * slow
        floor = skia.Paint(AntiAlias=True)
        floor.setShader(skia.GradientShader.MakeRadial((0, 0), R, [C(mix((22, 18, 46), rc, 0.06)), C(mix((12, 10, 28), rc, 0.10 + 0.10 * heat))]))
        c.drawCircle(0, 0, R * rs, floor)
        a0, a1, k, u = gs.blades(ts)
        op = gs.SWEEP * (1 - float(gs.ease(u)))
        mv = k % 2
        am, aw = (a0, a1) if mv == 0 else (a1, a0)
        sp = max(0.0, gs.aperture(ts - 1 / FPS)[0] - op) if u > 0.15 else 0.0
        for j in range(1, 6):                                  # sillage de la mâchoire mobile
            g0 = am - gs.HALF - sp * 1.1 * (j - 0.5)
            c.drawPath(sector(g0, max(0.001, sp * 0.55), 0, RB - 4), fill((150, 135, 255), 88 * (1 - j / 6)))
        hot = float(np.clip(1 - op / 1.6, 0, 1)) if u > 0.15 else math.exp(-6 * u * gs.period(k))
        draw_blade(c, aw, 1, hot, -1 if u > 0.15 else 1)
        draw_blade(c, am, 1, hot, 1 if u > 0.15 else -1)
        for a, nb in last:                                     # éclair sur la ligne de contact, onde de choc
            if a < 0.22 and k:
                b = am - gs.HALF
                q = 1 - a / 0.22
                c.drawLine(0, 0, math.cos(b) * RB, math.sin(b) * RB, line(HOT, 4 + 26 * q * q, 255 * q, BlendMode=skia.BlendMode.kPlus))
            if a < 0.5:
                q = 1 - a / 0.5
                c.drawCircle(0, 0, R + 10 + 420 * a, line(np.asarray(rc) * 0.6 * q, 2 + 12 * q, BlendMode=skia.BlendMode.kPlus))
        si = ts * FPS
        i0 = min(int(si + 1e-6), tl.ns - 1)
        P, g, ids = tl.at(i0)
        i1 = max(i0 - 1, 0)
        Pp, _, idp = tl.at(i1)
        V = np.zeros_like(P)
        _, ia, ib = np.intersect1d(ids, idp, return_indices=True)
        V[ia] = P[ia] - Pp[ib]
        P = P + tl.noise[(f + ids) % tl.nf] * 5 * slow
        c.save()
        disc = skia.Path()
        disc.addCircle(0, 0, (R + 4) * rs)
        c.clipPath(disc, True)
        draw_balls(c, P, g, tl.born[ids], ts, V)
        c.restore()
        c.drawCircle(0, 0, 20, fill((205, 196, 255)))
        c.drawCircle(0, 0, 11, fill((44, 38, 92)))
        s = tl.sp
        ix = np.nonzero((s["t"] <= ts) & (ts - s["t"] < s["life"]))[0]
        for j in ix.tolist():
            a = ts - s["t"][j]
            q = 1 - a / s["life"][j]
            x, y = s["x"][j] + s["vx"][j] * a, s["y"][j] + s["vy"][j] * a
            c.drawLine(float(x), float(y), float(x - s["vx"][j] * 0.02), float(y - s["vy"][j] * 0.02),
                       line(s["rgb"][j] * q, float(s["w"][j]), BlendMode=skia.BlendMode.kPlus))
        # paroi, de plus en plus chaude, puis fissurée
        c.drawCircle(0, 0, (R + 5) * rs, line(mix(rc, (255, 255, 255), 0.6 * max(pulse, slow)), 10 + 5 * pulse + 6 * heat))
        for lim, pts in tl.cracks:
            if cnt >= lim:
                m = 6 if cnt > lim * 1.25 else 4
                p = skia.Path()
                p.moveTo(*pts[0])
                for x, y in pts[1:m]:
                    p.lineTo(x, y)
                c.drawPath(p, line(mix(rc, HOT, 0.35), 6))
    else:
        flash = 0.95 * math.exp(-7 * ea)
        shake = 55 * math.exp(-4 * ea)
        drag = (1 - math.exp(-1.6 * ea)) / 1.6
        fade = float(np.clip((1.35 - ea) / 0.6, 0, 1))
        if fade > 0:
            for sp, col, wd in ((2300, HOT, 34), (1500, GOLD, 22), (900, (255, 70, 60), 16)):
                q = 1 - ea / 0.9
                if q > 0:
                    c.drawCircle(0, 0, 120 + sp * ea, line(np.asarray(col) * q, wd * q + 1, BlendMode=skia.BlendMode.kPlus))
            a0, a1, _, _ = gs.blades((tl.ns - 1) / FPS)
            n = 0
            for a, half in ((a0, gs.HALF), (a1, gs.HALF)):     # éclats des mâchoires
                for r0, r1 in ((20, 140), (140, 255), (255, RB)):
                    for j in range(3):
                        b, h3 = a + (j - 1) * half * 2 / 3, half / 3
                        rm = (r0 + r1) / 2
                        d = tl.sh_v[n] * 0.8 * drag
                        c.save()
                        c.translate(math.cos(b) * (rm + d), math.sin(b) * (rm + d))
                        c.rotate(math.degrees(tl.sh_w[n] * ea))
                        c.scale(fade, fade)
                        c.translate(-math.cos(b) * rm, -math.sin(b) * rm)
                        p = sector(b, h3, r0, r1)
                        c.drawPath(p, blade_paint())
                        c.drawPath(p, line((205, 196, 255), 4))
                        c.restore()
                        n += 1
            for j in range(40):                                # éclats de la paroi
                b = (j + 0.5) * math.pi / 20
                d = tl.sh_v[n] * drag
                c.save()
                c.translate(math.cos(b) * (R + d), math.sin(b) * (R + d))
                c.rotate(math.degrees(b + tl.sh_w[n] * ea))
                c.drawLine(0, -30 * fade, 0, 30 * fade, line(ring_color(gs.LIMIT), 13 * fade + 1))
                c.restore()
                n += 1
            P, g, _ = tl.at(tl.ns - 1)
            Q = P + tl.ex_v * drag
            on = (np.abs(Q[:, 0]) < 640) & (Q[:, 1] > -1100) & (Q[:, 1] < 1000)
            r = gs.RAD[g] * (1 + 0.5 * math.exp(-3 * ea)) * fade
            for j in np.nonzero(on)[0].tolist():
                vx, vy = (tl.ex_v[j] * math.exp(-1.6 * ea) * 0.03).tolist()
                x, y = Q[j].tolist()
                c.drawLine(x, y, x - vx, y - vy, line(GEN_RGB[g[j]], float(r[j]) * 1.2, 110))
                c.drawCircle(x, y, float(r[j]), fill(mix(GEN_RGB[g[j]], (255, 255, 255), math.exp(-6 * ea))))
        if ra >= 0:                                            # retour exact à la première image
            def back(x):
                x = min(1.0, max(0.0, x))
                return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2
            q = back(ra / 0.45)
            tn = tv - tl.D
            if q > 0.01:
                floor = skia.Paint(AntiAlias=True)
                floor.setShader(skia.GradientShader.MakeRadial((0, 0), R * q, [C(mix((22, 18, 46), rc, 0.06)), C(mix((12, 10, 28), rc, 0.1008))]))
                c.drawCircle(0, 0, R * q, floor)
                c.drawCircle(0, 0, (R + 5) * q, line(rc, 10.05 * min(1, q)))
            P, g, ids = tl.at(0)
            V0 = (tl.at(1)[0] - P) * FPS
            for j in range(len(P)):
                q = back((ra - 0.2 - 0.45 * j / gs.N0) / 0.3)
                if q > 0.01:
                    x, y = (P[j] + V0[j] * tn).tolist()
                    c.save()
                    c.translate(x, y)
                    c.scale(q, q)
                    draw_balls(c, np.zeros((1, 2)), g[j:j + 1], np.array([-9.0]), 0.0)
                    c.restore()
            q = back((ra - 0.15) / 0.45)
            if q > 0.01:
                a0, a1, k, u = gs.blades(tn)
                op = gs.SWEEP * (1 - float(gs.ease(u)))
                sp = max(0.0, gs.aperture(tn - 1 / FPS)[0] - op)
                for j in range(1, 6):
                    c.drawPath(sector(a0 - gs.HALF - sp * 1.1 * (j - 0.5), max(0.001, sp * 0.55), 0, (RB - 4) * q),
                               fill((150, 135, 255), 88 * (1 - j / 6)))
                hot = float(np.clip(1 - op / 1.6, 0, 1))
                draw_blade(c, a1, q, hot, -1)
                draw_blade(c, a0, q, hot, 1)
            if ra > 0.15:
                c.drawCircle(0, 0, 20, fill((205, 196, 255)))
                c.drawCircle(0, 0, 11, fill((44, 38, 92)))
    c.restore()
    # halo : image réduite, seuillée, floutée, puis ajoutée
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 50, 0)
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    glow += G["amb"] * np.asarray(rc)[None, None, ::-1] * ((0.03 + 0.07 * heat) if ea < 0 else 0.03)
    glow += 255 * flash * (0.35 + 0.65 * G["amb"]) * (np.asarray(HOT)[::-1] / 255)
    glow = np.clip(glow, 0, 255).astype(np.uint8)
    im = skia.Image.fromarray(np.concatenate([glow, np.full((H // 4, W // 4, 1), 255, np.uint8)], 2).copy(), colorType=skia.kBGRA_8888_ColorType)
    c.drawImageRect(im, skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(BlendMode=skia.BlendMode.kPlus))
    # tremblement : la scène se décale, pas les textes
    out, c = G["out"], G["s_out"].getCanvas()
    ox, oy = (float(v) * shake for v in tl.noise[f])
    m = 1 + 2 * shake / W
    c.save()
    c.translate(W / 2 + ox, H / 2 + oy)
    c.scale(m, m)
    c.translate(-W / 2, -H / 2)
    c.drawImage(skia.Image.fromarray(scene, colorType=skia.kBGRA_8888_ColorType), 0, 0)
    c.restore()
    # textes, hors des zones couvertes par TikTok
    y = 190.0
    for j, ln in enumerate(G["title"]):
        size = 100 if j else 62
        text(c, ln, CX, y, size, GOLD if j else (255, 255, 255), 8)
        y += 92
    pop = max([0.22 * math.exp(-8 * a) for a, _ in last] + [0.25 * math.exp(-3 * ea) if ea >= 0 else 0.0])
    shown, col = cnt, mix(rc, (255, 255, 255), 0.25)
    if ea >= 0:
        col = GOLD
        if ra > 0:
            q = min(1.0, ra / 0.6)
            shown = int(round(gs.LIMIT * (gs.N0 / gs.LIMIT) ** q))
            col = mix(GOLD, mix(rc, (255, 255, 255), 0.25), q)
    text(c, f"{shown:,}".replace(",", " "), CX, 452, 170, col, 10, 1 + pop)
    # une pastille numérotée par génération
    gap = min(66, 800 / tl.ngen)
    for j in range(tl.ngen):
        x = CX + (j - (tl.ngen - 1) / 2) * gap
        on = (ts >= tl.unlock[j]) if (ea < 0 or ra < 0) else (j == 0 or ra < 0.6 * (1 - j / tl.ngen))
        if on:
            s = 1 + (0.7 * math.exp(-5 * (ts - tl.unlock[j])) if ea < 0 and j else 0)
            c.drawCircle(x, 1488, 26 * s, fill(GEN_RGB[j]))
            text(c, str(j + 1), x, 1488, 28, (12, 10, 26), 0, s)
        else:
            c.drawCircle(x, 1488, 22, line((92, 86, 130), 4))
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
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--title", default="ÇA EXPLOSE À|1 000 BILLES", help="deux lignes séparées par |")
    ap.add_argument("--out", default="ball_grinder.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None, help="images PNG sans ffmpeg : secondes séparées par des virgules, boom ou last")
    ap.add_argument("--frames-dir", default="frames")
    ap.add_argument("--wav", default=None, help="son seul en WAV, sans ffmpeg")
    a = ap.parse_args()
    init(a.seed, a.title)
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
            f = tl.nf - 1 if tok == "last" else tl.boom_f + 5 if tok == "boom" else int(round(float(tok) * FPS))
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
            with Pool(jobs, initializer=init, initargs=(a.seed, a.title)) as pool:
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
