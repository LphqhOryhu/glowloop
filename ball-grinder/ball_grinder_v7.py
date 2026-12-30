#!/usr/bin/env python3
"""
Ball Grinder v7 : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle. Dans l'espace.

Deux masses de roche lunaire montent chacune de leur côté et se percutent en haut, puis
redescendent et se percutent en bas. Chaque bille prise entre elles se casse en deux billes d'une nouvelle
génération. À 2 500 billes, supernova et la vidéo reprend au début.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
La simulation de la graine 9 est fournie (sim_v5_9.npz) : la vidéo est la même partout.
Une autre graine est calculée au premier lancement (environ 10 s), puis gardée.

    python ball_grinder_v7.py --seed 9 --out ball_grinder_v7.mp4
    python ball_grinder_v7.py --frames 0,0.5,10,boom,last      # images PNG, sans ffmpeg
    python ball_grinder_v7.py --wav son.wav                    # son seul, sans ffmpeg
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

import grinder_sim_v5 as gs

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
CX, CY, R = 540.0, 1010.0, gs.R
NEON = (255, 204, 77)            # jaune soleil : paroi, jauge, fissures
HOT = (255, 250, 236)            # crème : compteur, éclairs, billes qui viennent de naître
ROCK, CRATER, EDGE = (150, 144, 184), (112, 106, 150), (206, 201, 232)
DIM = (62, 56, 110)              # jauge éteinte
SPACE = (5, 4, 20)               # intérieur de l'arène
PAL = np.array([(255, 209, 92), (255, 118, 105), (72, 214, 198), (104, 158, 255), (201, 138, 255), (255, 160, 208)], float)
QUESTION, LABEL, ERROR = "Ça explose au combientième choc ?", "CHOCS", "SUPERNOVA"
QUESTION_S = 3.4                  # la question laisse ensuite la place au mot CHOCS
SLOW_F = 24                      # images de ralenti entre la 2500e bille et l'explosion
END_S = 2.8                      # explosion, puis retour à la première image
REFORM_S = 1.5                   # tout se rassemble avant de reboucler
BG_TOP, BG_BOT = (13, 10, 40), (13, 10, 40)
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]



# ---------------------------------------------------------------- chronologie
class Timeline:
    def __init__(self, seed):
        self.seed = seed
        path = os.path.join(HERE, f"sim_v5_{seed}.npz")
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
                       life=rng.uniform(0.18, 0.5, m), w=rng.uniform(2.5, 5.5, m))
        # fissures de la paroi : une de plus à chaque palier
        self.cracks = []
        for j, th0 in enumerate(rng.permutation(np.arange(16) * math.pi / 8 + 0.2)):
            pts, th, rr = [], th0, R + 9
            for _ in range(7):
                pts.append((math.cos(th) * rr, math.sin(th) * rr))
                rr += rng.uniform(9, 17)
                th += rng.uniform(-0.045, 0.045)
            self.cracks.append((int(200 * 9.7 ** (j / 15)), pts))
        # explosion : billes, morceaux de paroi et de mâchoires
        p = self.at(self.ns - 1)[0]
        d = p / np.maximum(np.hypot(p[:, 0], p[:, 1]), 1)[:, None]
        self.ex_v = d * rng.uniform(500, 3300, len(p))[:, None] + rng.normal(0, 260, (len(p), 2))
        self.sh_v, self.sh_w = rng.uniform(900, 2400, 80), rng.uniform(-9, 9, 80)
        # étoiles éjectées à chaque choc
        self.chars = []
        for k, (t, nb) in enumerate(self.claps):
            for _ in range(int(8 + 3.2 * math.log2(nb + 1))):
                th = gs.clap_angle(k) + rng.normal(0, 0.42)
                v, r0 = rng.uniform(260, 1150), rng.uniform(R * 0.75, R + 20)
                self.chars.append((t, math.cos(th) * r0, math.sin(th) * r0, math.cos(th) * v, math.sin(th) * v,
                                   rng.uniform(0.45, 0.95), int(rng.integers(len(PAL))), rng.uniform(30, 52)))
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
    key = 196.0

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
        env[f] = max(0.0, gs.aperture(t - 0.008) - gs.aperture(t + 0.008)) / 0.016 / 5.5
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
    # la 2500e bille : montée brève, silence, explosion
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
        pan(pluck(key * 2 * 2 ** ((PENTA[j % 5] + 12 * (j // 5)) / 12), 0.5, 8), tl.D - REFORM_S + 0.25 + 0.12 * j, 0.13)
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
        c.drawPath(path, line(BG_TOP, outline * 2))
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
    c.restore()
    return w * scale


def init(seed):
    G.clear()
    G.update(tl=Timeline(seed), face=load_face())
    ys, xs = np.mgrid[0:H, 0:W]
    q = (ys / H)[:, :, None]
    bg = np.array(BG_TOP)[None, None, :] * (1 - q) + np.array(BG_BOT)[None, None, :] * q
    G["bg"] = np.concatenate([np.round(bg[:, :, ::-1]), np.full((H, W, 1), 255.0)], 2).astype(np.uint8)
    rng = np.random.default_rng(7)
    G["stars"] = [(rng.uniform(0, W), rng.uniform(0, H), z, rng.uniform(0, 6.28), int(rng.integers(4, 12)))
                  for z in (1, 1, 1, 2, 2, 3) for _ in range(38 if z == 1 else 20 if z == 2 else 12)]
    G["mass"] = mass_picture()
    G["scene"], G["out"] = np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 4), np.uint8)
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.12 * np.exp(-2 * np.pi ** 2 * 2.2 ** 2 * f2) + 0.12 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]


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


def mass_picture():
    """une masse, dessinée une fois autour de l'angle 0 : roche unie avec des cratères"""
    rng = np.random.default_rng(4)
    rec = skia.PictureRecorder()
    c = rec.beginRecording(skia.Rect.MakeLTRB(-R - 20, -R - 20, R + 20, R + 20))
    path = sector(0.0, gs.HALF - 0.005, 0, R + 1)
    c.drawPath(path, fill(ROCK))
    c.save()
    c.clipPath(path, True)
    done = []
    for size in (46, 38, 30, 26, 22, 18, 18, 14, 14, 12, 12, 10, 10, 10):
        for _ in range(300):
            rr, a = rng.uniform(90, R - 5), rng.uniform(-gs.HALF, gs.HALF)
            x, y = rr * math.cos(a), rr * math.sin(a)
            if all(math.hypot(x - u, y - v) > size + w + 12 for u, v, w in done):
                done.append((x, y, size))
                c.drawCircle(x, y, size, fill(CRATER))
                break
    c.restore()
    c.drawPath(sector(0.0, gs.HALF - 0.011, 12, R - 3), line(EDGE, 7))
    return rec.finishRecordingAsPicture()


def draw_blade(c, a, tv, scale=1.0):
    c.save()
    c.scale(scale, scale)
    c.rotate(math.degrees(a))
    c.drawPicture(G["mass"])
    c.restore()


def star(c, x, y, r, col, alpha=255, rot=0.0):
    """étoile à quatre branches"""
    p = skia.Path()
    for j in range(8):
        a, q = rot + j * math.pi / 4, r if j % 2 == 0 else r * 0.32
        (p.lineTo if j else p.moveTo)(x + q * math.cos(a), y + q * math.sin(a))
    p.close()
    c.drawPath(p, fill(col, alpha))


def draw_space(c, tv, D):
    """étoiles qui défilent (nombre entier de tours par boucle) et deux planètes unies au loin"""
    for x, y, z, ph, tw in G["stars"]:
        y = (y + z * (H + 40) * tv / D) % (H + 40) - 20
        q = 0.7 + 0.3 * math.sin(ph + 2 * math.pi * tw * tv / D)
        if z == 3:
            star(c, x, y, 15 * q, (190, 184, 240), 210)
        else:
            c.drawCircle(x, y, 1.6 * z, fill((168, 160, 226), 200 * q))
    c.save()                                                   # planète à anneau
    c.translate(850, 1690)
    c.rotate(-18)
    ring = skia.Rect.MakeLTRB(-215, -46, 215, 46)
    c.drawArc(ring, 180, 180, False, line((150, 92, 170), 16))
    c.drawCircle(0, 0, 128, fill((108, 62, 150)))
    c.save()
    disc = skia.Path()
    disc.addCircle(0, 0, 128)
    c.clipPath(disc, True)
    for y, h in ((-82, 22), (-34, 14), (52, 30)):
        c.drawRect(skia.Rect.MakeXYWH(-130, y, 260, h), fill((128, 76, 170)))
    c.restore()
    c.drawArc(ring, 0, 180, False, line((190, 122, 200), 16))
    c.restore()
    c.drawCircle(165, 1660, 62, fill((40, 98, 134)))
    for x, y, q in ((145, 1640, 15), (190, 1672, 19), (150, 1690, 9)):
        c.drawCircle(x, y, q, fill((30, 78, 114)))


def draw_shards(c, tl, a0, a1, dist, turn, size):
    """les deux masses en 18 morceaux, écartés du centre : ils partent à l'explosion et reviennent à la fin"""
    n = 0
    for a in (a0, a1):
        for r0, r1 in ((0, 170), (170, 310), (310, R + 2)):
            for j in range(3):
                b0, h3 = (j - 1) * gs.HALF * 2 / 3, gs.HALF / 3
                b, rm, d = a + b0, (r0 + r1) / 2, tl.sh_v[n] * dist
                c.save()
                c.translate(math.cos(b) * (rm + d), math.sin(b) * (rm + d))
                c.rotate(math.degrees(tl.sh_w[n] * turn))
                c.scale(size, size)
                c.translate(-math.cos(b) * rm, -math.sin(b) * rm)
                c.rotate(math.degrees(a))
                c.clipPath(sector(b0, h3 + 0.004, r0, r1 + 1), True)
                c.drawPicture(G["mass"])
                c.restore()
                n += 1


def draw_gauge(c, share, scale=1.0, hot=0.0):
    """graduations autour de l'arène : elles s'allument depuis le bas, des deux côtés, et se rejoignent en haut à la limite"""
    n = 60
    lit = share * n
    for j in range(n):
        for side in (-1, 1):
            a = math.pi / 2 + side * (j + 0.5) * math.pi / n
            on = j < lit
            r0, r1 = (R + 24) * scale, (R + (46 if j % 5 == 0 else 38)) * scale
            col = (np.asarray(NEON) * (1 - hot) + np.asarray(HOT) * hot) if on else DIM
            c.drawLine(math.cos(a) * r0, math.sin(a) * r0, math.cos(a) * r1, math.sin(a) * r1, line(col, 9 if on else 5))


def ball_colors(ids, h=0.0):
    """une couleur unie par bille, blanchie de h (0 à 1) juste après sa naissance"""
    k = (np.asarray(ids, np.int64) * 2654435761 >> 7) % len(PAL)
    h = np.broadcast_to(np.asarray(h, float), k.shape)[:, None]
    return PAL[k] * (1 - h) + np.array(HOT) * h


def draw_balls(c, P, ids, age=None, V=None):
    """petites planètes unies ; celles qui viennent de naître sont claires et laissent une traînée"""
    cols = ball_colors(ids, 0.0 if age is None else np.clip(1 - age / 0.2, 0, 1)).tolist()
    if V is not None:
        sp = np.hypot(V[:, 0], V[:, 1])
        for j in np.nonzero(sp > 7)[0].tolist():
            k = 2.6 * min(1.0, 20 / sp[j])
            x, y = P[j].tolist()
            c.drawLine(x, y, x - float(V[j, 0]) * k, y - float(V[j, 1]) * k, line(cols[j], gs.RAD * 1.1, 110))
    pts, dark = P.tolist(), fill(SPACE)
    for x, y in pts:
        c.drawCircle(x, y, gs.RAD + 1.2, dark)
    for (x, y), col in zip(pts, cols):
        c.drawCircle(x, y, gs.RAD - 0.7, fill(col))


def frame(f):
    """dessine l'image f et renvoie le tableau BGRA (H, W, 4)"""
    tl = G["tl"]
    f = int(f) % tl.nf
    tv, ts = f / FPS, tl.sim_time(f)
    ea = tv - tl.boom                                          # temps depuis l'explosion
    ra = tv - (tl.D - REFORM_S)                                # temps depuis le début de la reformation
    cnt = tl.count(f)
    heat = cnt / gs.LIMIT
    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    draw_space(c, tv, tl.D)
    shake = 0.0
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
        rs = 1 + 0.018 * pulse + 0.035 * slow
        c.drawCircle(0, 0, R * rs, fill(SPACE))
        draw_gauge(c, heat, rs, min(1.0, pulse + slow))
        a0, a1, k, u = gs.blades(ts)
        c.save()
        c.scale(rs, rs)                                        # les masses restent collées à la paroi
        draw_blade(c, a0, tv)
        draw_blade(c, a1, tv)
        c.drawCircle(0, 0, 9, fill(EDGE))
        c.restore()
        for a, _ in last:                                      # onde de choc, de plus en plus fine
            if a < 0.4:
                c.drawCircle(0, 0, R + 10 + 420 * a, line(NEON, 9 * (1 - a / 0.4)))
            if a < 0.25 and k:                                 # éclair sur la ligne de choc
                b, q = gs.clap_angle(k - 1), 1 - a / 0.25
                c.drawLine(0, 0, math.cos(b) * R, math.sin(b) * R, line(HOT, 4 + 22 * q * q))
        si = ts * FPS
        i0 = min(int(si + 1e-6), tl.ns - 1)
        P, g, ids = tl.at(i0)
        V = np.zeros_like(P)
        if i0:
            Pp, _, idp = tl.at(i0 - 1)
            _, ia, ib = np.intersect1d(ids, idp, return_indices=True)
            V[ia] = P[ia] - Pp[ib]
        P = P + tl.noise[(f + ids) % tl.nf] * 5 * slow
        c.save()
        disc = skia.Path()
        disc.addCircle(0, 0, (R + 4) * rs)
        c.clipPath(disc, True)
        draw_balls(c, P, ids, ts - tl.born[ids], V)
        c.restore()
        s = tl.sp
        ix = np.nonzero((s["t"] <= ts) & (ts - s["t"] < s["life"]))[0]
        for j in ix.tolist():
            a = ts - s["t"][j]
            q = 1 - a / s["life"][j]
            x, y = s["x"][j] + s["vx"][j] * a, s["y"][j] + s["vy"][j] * a
            tail = float(x - s["vx"][j] * 0.02), float(y - s["vy"][j] * 0.02)
            w = float(s["w"][j]) * q
            c.drawLine(float(x), float(y), *tail, line(SPACE, w + 4))      # cerne sombre, visible sur les masses
            c.drawLine(float(x), float(y), *tail, line(PAL[j % len(PAL)], w))

        for t, x, y, vx, vy, life, ch, size in tl.chars:       # étoiles éjectées
            a = ts - t
            if 0 <= a < life:
                q = 1 - a / life
                x, y = x + vx * a * (1 - 0.35 * a), y + vy * a * (1 - 0.35 * a)
                star(c, x, y, size * 0.75 * min(1.0, 2 * q), PAL[ch], 255, 3 * a)
        # paroi, de plus en plus chaude, puis fissurée
        c.drawCircle(0, 0, (R + 5) * rs, line([a + (b - a) * min(1.0, pulse + slow) for a, b in zip(NEON, HOT)], 10 + 5 * pulse + 6 * heat))
        for lim, pts in tl.cracks:
            if cnt >= lim:
                m = 6 if cnt > lim * 1.25 else 4
                p = skia.Path()
                p.moveTo(*pts[0])
                for x, y in pts[1:m]:
                    p.lineTo(x, y)
                c.drawPath(p, line(NEON, 6))
    else:
        shake = 55 * math.exp(-4 * ea)
        drag = (1 - math.exp(-1.6 * ea)) / 1.6
        fade = float(np.clip((1.35 - ea) / 0.6, 0, 1))
        if fade > 0:
            core = 560 * math.exp(-5.5 * ea) * min(1.0, 0.3 + ea * 12)
            star(c, 0, 0, core * 2.6, PAL[0], 255, 0.4 * ea)     # cœur de la supernova
            star(c, 0, 0, core * 2.0, PAL[1], 255, 0.785 + 0.4 * ea)
            for sp, wd, col in ((2300, 34, PAL[4]), (1500, 24, PAL[1]), (900, 18, PAL[0])):
                q = 1 - ea / 0.9
                if q > 0:
                    c.drawCircle(0, 0, 120 + sp * ea, line(col, wd * q))
            draw_shards(c, tl, *gs.blades((tl.ns - 1) / FPS)[:2], 0.8 * drag, ea, fade)
            n = 18
            c.drawCircle(0, 0, core, fill(HOT))
            for j in range(40):                                # éclats de la paroi
                b = (j + 0.5) * math.pi / 20
                d = tl.sh_v[n] * drag
                c.save()
                c.translate(math.cos(b) * (R + d), math.sin(b) * (R + d))
                c.rotate(math.degrees(b + tl.sh_w[n] * ea))
                c.drawLine(0, -30 * fade, 0, 30 * fade, line(NEON, 13 * fade + 1))
                c.restore()
                n += 1
            P, g, ids = tl.at(tl.ns - 1)
            cols = ball_colors(ids, math.exp(-4 * ea)).tolist()
            Q = P + tl.ex_v * drag
            on = (np.abs(Q[:, 0]) < 640) & (Q[:, 1] > -1100) & (Q[:, 1] < 1000)
            r = gs.RAD * np.ones(len(P)) * (1 + 0.5 * math.exp(-3 * ea)) * fade
            for j in np.nonzero(on)[0].tolist():
                x, y = Q[j].tolist()
                vx, vy = (tl.ex_v[j] * math.exp(-1.6 * ea) * 0.03).tolist()
                c.drawLine(x, y, x - vx, y - vy, line(cols[j], float(r[j]) * 1.1, 110))
                c.drawCircle(x, y, float(r[j]), fill(cols[j]))
        if ra >= 0:                                            # tout revient, sans coupure, à la première image
            def ease(x):
                x = min(1.0, max(0.0, x))
                return x * x * x * (x * (6 * x - 15) + 10)
            tn = tv - tl.D
            q = ease(ra / 0.8)
            c.saveLayerAlpha(None, int(255 * q))
            m = 1.12 - 0.12 * ease(ra / 1.1)
            c.drawCircle(0, 0, R * m, fill(SPACE))
            draw_gauge(c, gs.N0 / gs.LIMIT, m)
            c.drawCircle(0, 0, (R + 5) * m, line(NEON, 10 + 6 * gs.N0 / gs.LIMIT))
            c.restore()
            a0, a1, _, _ = gs.blades(tn)
            q = ease(ra / 1.2)
            if q < 1:
                draw_shards(c, tl, a0, a1, 0.62 * (1 - q), 0.35 * (1 - q), min(1.0, 0.25 + q))
            else:
                draw_blade(c, a0, tv)
                draw_blade(c, a1, tv)
            c.saveLayerAlpha(None, int(255 * ease((ra - 0.7) / 0.5)))
            c.drawCircle(0, 0, 9, fill(EDGE))
            c.restore()
            P, g, ids = tl.at(0)
            V0 = (tl.at(1)[0] - P) * FPS
            m = np.minimum(1.0, (R - gs.RAD) / np.hypot(*(P + V0 * tn).T))[:, None]
            far = 1100 + 500 * (np.arange(len(P)) * 0.618 % 1)[:, None]
            q = np.array([ease((ra - 0.25 * (j * 0.382 % 1)) / 1.1) for j in range(len(P))])[:, None]
            Q = (P + V0 * tn) * m + P / np.hypot(*P.T)[:, None] * far * (1 - q)
            draw_balls(c, Q, ids)
    c.restore()
    # halo : image réduite, seuillée, floutée, puis ajoutée
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 45, 0) * 1.3
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    glow = np.clip(glow, 0, 255).astype(np.uint8)
    im = skia.Image.fromarray(np.concatenate([glow, np.full((H // 4, W // 4, 1), 255, np.uint8)], 2).copy(), colorType=skia.kBGRA_8888_ColorType)
    c.drawImageRect(im, skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(BlendMode=skia.BlendMode.kLighten))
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
    # question ou légende, puis compteur de chocs
    def smooth(x):
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)
    ask = 1 - smooth((tv - QUESTION_S) / 0.3) if ra < 0 else smooth((ra - 0.9) / 0.4)
    if ask > 0:
        text(c, QUESTION, CX, 208, 46, NEON, alpha=ask)
    if ea < 0 and tv > QUESTION_S + 0.3:                       # l'un après l'autre, jamais superposés
        text(c, LABEL, CX, 208, 54, NEON, alpha=smooth((tv - QUESTION_S - 0.3) / 0.3), outline=10)
    elif ea >= 0 and ask < 1:
        text(c, ERROR, CX, 208, 66, NEON, alpha=1 - smooth(ra / 0.5), outline=10 if ra < 0 else 0)
    done = sum(t <= tv for t, _ in tl.claps)
    if ea >= 0:                                                # le choc de trop, puis retour à zéro
        done = int(round((len(tl.claps) + 1) * (1 - smooth((ra - 0.2) / 0.9))))
    pop = max([0.16 * math.exp(-8 * a) for a, _ in last] + [0.2 * math.exp(-3 * ea) if ea >= 0 else 0.0])
    text(c, str(done), CX, 372, 230, HOT, 1 + pop, outline=12)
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
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--out", default="ball_grinder_v7.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None, help="images PNG sans ffmpeg : secondes séparées par des virgules, boom ou last")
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
