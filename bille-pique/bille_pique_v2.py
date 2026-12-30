#!/usr/bin/env python3
"""
Bille pique : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle. Style terminal, vert néon sur noir.

Une barre tourne, du centre à la paroi, et pousse les billes. Un petit couloir les emmène une par une sur un pique :
chaque bille piquée se casse en deux. Quand les billes sont trop serrées, tout explose et la vidéo reprend.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
La simulation de la graine 7 est fournie (pique_v2_7.npz) : la vidéo est la même partout.

    python bille_pique_v2.py --seed 7 --out bille_pique_v2.mp4
    python bille_pique_v2.py --frames 0,0.5,10,boom,last      # images PNG, sans ffmpeg
    python bille_pique_v2.py --wav son.wav                    # son seul, sans ffmpeg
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

import pique_sim_v2 as gs

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
CX, CY, R = 540.0, 1010.0, gs.R
NEON = (0, 255, 65)               # le vert de la vidéo
HOT = (200, 255, 212)             # le même vert, chauffé à blanc : pique, chocs, billes qui viennent de naître
DEEP = (0, 34, 9)                 # fond de la barre et du bloc du pique
DIM = (0, 78, 20)                 # graduations éteintes
GLYPHS = "0123456789ABCDEF<>{}[]/*+=$#;"
QUESTION, LABEL, ERROR = "Ça explose à combien ?", "BILLES PIQUÉES", "! OVERFLOW"
QUESTION_S = 3.6                  # la question laisse ensuite la place à la légende du compteur
SLOW_F = 30                      # images de ralenti avant l'explosion
END_S = 2.4                      # explosion, puis retour à la première image
REFORM_S = 1.1                   # l'arène se reforme pendant la dernière seconde
ZOOM, ZOOM_T0, ZOOM_T1 = 1.75, 0.55, 1.9      # la vidéo commence près du pique, puis recule
ZOOM_BACK = 0.75                 # et y revient juste avant la boucle
STEP = 100                       # un gros choc toutes les 100 billes piquées
BG_TOP = (0, 0, 0)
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
        path = os.path.join(HERE, f"pique_v2_{seed}.npz")
        if not os.path.exists(path):
            print("Simulation...", flush=True)
            fr, hits, full = gs.simulate(seed)
            if full is None:
                sys.exit("Cette graine ne déborde pas : en essayer une autre.")
            np.savez_compressed(path, n=np.array([len(p) for p, _, _ in fr]), full=full, hits=hits,
                                pos=np.concatenate([np.round(p * 32).astype(np.int16) for p, _, _ in fr]),
                                ids=np.concatenate([i.astype(np.int16) for _, i, _ in fr]),
                                cr=np.concatenate([np.round(c * 255).astype(np.uint8) for _, _, c in fr]))
        z = np.load(path)
        self.n, self.full, self.hits = z["n"], int(z["full"]), z["hits"]
        self.off = np.concatenate([[0], np.cumsum(self.n)])
        self.pos, self.ids, self.cr = z["pos"] / 32.0, z["ids"].astype(int), z["cr"] / 255.0
        self.ns = len(self.n)                                  # images simulées
        self.boom_f = self.full + SLOW_F
        self.boom = self.boom_f / FPS
        self.nf = self.boom_f + int(round(END_S * FPS))
        self.D = self.nf / FPS
        self.n0 = int(self.n[0])
        self.ht = self.hits[:, 0]
        self.born = np.full(self.ids.max() + 1, -9.0)          # instant de naissance de chaque bille
        for i, t in enumerate(self.ht):                        # deux billes de plus à chaque bille piquée
            self.born[self.n0 + 2 * i:self.n0 + 2 * i + 2] = t
        nh = len(self.ht)
        gap = np.diff(self.ht, prepend=-1.0)
        self.power = np.clip(0.25 + 1.6 * (gap - 0.09), 0.25, 1.0)      # un choc isolé compte plus qu'une rafale
        self.big = [i for i in range(nh) if (i + 1) % STEP == 0]
        self.power[self.big] = 1.4
        self.power[0] = 1.4
        rng = np.random.default_rng(seed + 77)
        # étincelles et caractères de chaque bille piquée
        rep = np.round(9 + 12 * self.power).astype(int)
        ix = np.repeat(np.arange(nh), rep)
        m = len(ix)
        th = math.pi / 2 + rng.normal(0, 0.95, m)              # surtout vers l'intérieur
        v = rng.uniform(250, 1250, m)
        self.sp = dict(t=self.ht[ix], x=self.hits[ix, 1], y=self.hits[ix, 2], vx=np.cos(th) * v, vy=np.sin(th) * v,
                       life=rng.uniform(0.18, 0.5, m), w=rng.uniform(3, 7, m))
        self.chars = []
        for i, t in enumerate(self.ht):
            for _ in range(int(round(1 + 5 * max(0, self.power[i] - 0.25)))):
                a, v = -math.pi / 2 + rng.normal(0, 0.8), rng.uniform(260, 800)
                self.chars.append((t, self.hits[i, 1], self.hits[i, 2] - 30, math.cos(a) * v, math.sin(a) * v,
                                   rng.uniform(0.4, 0.8), GLYPHS[rng.integers(len(GLYPHS))], rng.uniform(30, 48)))
        # fissures de la paroi : de plus en plus nombreuses
        self.cracks = []
        for j, th0 in enumerate(rng.permutation(np.arange(16) * math.pi / 8 + 0.2)):
            pts, th, rr = [], th0, wall_r(th0) + 9
            for _ in range(7):
                pts.append((math.cos(th) * rr, math.sin(th) * rr))
                rr += rng.uniform(9, 17)
                th += rng.uniform(-0.045, 0.045)
            self.cracks.append((int(24 + (nh - 30) * (j / 15) ** 0.9), pts))
        # explosion
        p = self.at(self.ns - 1)[0]
        d = p / np.maximum(np.hypot(p[:, 0], p[:, 1]), 1)[:, None]
        self.ex_v = d * rng.uniform(500, 3300, len(p))[:, None] + rng.normal(0, 260, (len(p), 2))
        self.sh_v, self.sh_w = rng.uniform(900, 2400, 80), rng.uniform(-9, 9, 80)
        self.noise = rng.uniform(-1, 1, (self.nf, 2))

    def at(self, f):
        s = slice(self.off[f], self.off[f + 1])
        return self.pos[s], self.ids[s], self.cr[s]

    def sim_time(self, f):
        """instant de la simulation montré par l'image f (ralenti juste avant l'explosion)"""
        if f <= self.full:
            return f / FPS
        q = min(1.0, (f - self.full) / SLOW_F)
        return (self.full + q * (self.ns - 1 - self.full)) / FPS

    def count(self, f):
        return int((self.ht <= self.sim_time(f) + 1e-6).sum())

    def fill_at(self, f):
        return (self.n[min(f, self.ns - 1)] - 0.0) / self.n[-1]

    def describe(self):
        c = [int((self.ht < s).sum()) for s in range(2, int(self.boom) + 2, 2)]
        return (f"graine {self.seed} : {self.D:.2f} s, {self.nf} images, {len(self.ht)} billes piquées, explosion à {self.boom:.2f} s\n"
                f"  billes piquées toutes les 2 s : {c}, première à {self.ht[0]:.2f} s")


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

    # souffle de la barre : un passage par tour, plus fort quand elle passe sous le pique
    tt = np.arange(n) / SR
    live = np.clip((tl.boom - 0.1 - tt) / 0.2, 0, 1)
    e = (0.35 + 0.65 * (0.5 + 0.5 * np.cos(gs.bar_angle(tt) - gs.TIP)) ** 3) * live
    for buf, s in ((L, 1), (Rr, 2)):
        buf += band(np.random.default_rng(s).standard_normal(n), 200, 800) * e * 0.05
    thud, snap = sweep(190, 55, 0.4, 11, 30, 1.6), noise(0.07, 55, 900, 7000, 9)
    crunch = noise(0.16, 24, 500, 5000, 10)
    nh = len(tl.ht)
    for i, t in enumerate(tl.ht):
        p, big = float(tl.power[i]), i in tl.big
        pan(snap, t, 0.10 + 0.16 * p)
        if p > 0.4:
            pan(crunch, t - 0.02, 0.13 * p)
        add(low, thud, t, 0.10 + 0.34 * p)
        # la mélodie monte puis redescend, et grimpe d'une octave au fil de la vidéo
        ch = PROG[(i // 16) % 4]
        k = i % 16
        k = k if k < 8 else 15 - k
        deg = ch[k % 4] + 12 * (k // 4) + (12 if i > nh * 0.6 else 0)
        pan(pluck(key * 2 * 2 ** (deg / 12), 0.6, 7, 1.1), t, 0.10 + 0.10 * p, 0.6 * R * math.sin(i * 2.1))
        if i % 16 == 0:
            pan(pluck(key / 2 * 2 ** (ch[0] / 12), 1.9, 1.8), t, 0.26)
        if big:
            for sm in ch:
                pan(pluck(key * 2 ** (sm / 12), 1.8, 2.2), t, 0.12)
            pan(noise(0.32, 13, 900, 9000, 60 + i), t - 0.02, 0.22)
    # nappe grave qui monte avec le remplissage
    b = [tl.ht[i] for i in range(0, nh, 16)] + [tl.full / FPS]
    b[0] = 0.0
    for k in range(len(b) - 1):
        T = b[k + 1] - b[k]
        x = np.arange(int(SR * T)) / SR
        s = sum(np.sin(2 * np.pi * key / 2 * 2 ** (sm / 12) * x) + 0.4 * np.sin(2 * np.pi * key * 2 ** (sm / 12) * x) for sm in PROG[k % 4])
        add(low, s * np.minimum(1, x / 0.05) * np.minimum(1, np.maximum(0, T - x) / 0.05), b[k], 0.012 + 0.024 * k / len(b))
    # montée brève, silence, explosion
    tb, tf0 = tl.boom, tl.full / FPS
    T = SLOW_F / FPS - 0.08
    x = np.arange(int(SR * T)) / SR
    pan(np.sin(2 * np.pi * np.cumsum(400 + 1400 * (x / T) ** 2) / SR) * np.minimum(1, x / 0.01) * np.minimum(1, (T - x) / 0.02), tf0, 0.12)
    add(low, sweep(150, 34, 2.0, 1.9, 12, 2.6), tb, 0.95)
    add(L, noise(1.8, 2.4, 500, 14000, 11), tb, 0.55)
    add(Rr, noise(1.8, 2.4, 500, 14000, 12), tb, 0.55)
    for j, sm in enumerate((-12, 0, 7, 12, 15, 19, 24)):
        pan(pluck(key * 2 ** (sm / 12), 2.2, 1.9, 1.5), tb + 0.004 * j, 0.15)
    for j in range(8):                                     # les billes du début reviennent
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
        c.drawPath(path, line(BG_TOP, outline * 2))
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
    c.restore()
    return w * scale


def init(seed):
    G.clear()
    G.update(tl=Timeline(seed), face=load_face())
    G["bg"] = np.zeros((H, W, 4), np.uint8)
    G["bg"][:, :, 3] = 255
    rng = np.random.default_rng(7)
    G["rain"] = [(20 + 43.5 * j + rng.uniform(-6, 6), rng.uniform(0, 1), int(rng.integers(2, 6)), int(rng.integers(9, 20)),
                  rng.integers(0, len(GLYPHS), 64)) for j in range(25)]
    G["bar"] = [bar_picture(j) for j in range(4)]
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


def wall_r(a):
    """rayon de la paroi : elle s'écarte avant le couloir, puis revient juste après le pique"""
    al = (a - gs.START + gs.GAP) % (2 * math.pi)
    if al > gs.GAP + gs.END - gs.START:
        return gs.RG
    g = min(1.0, al / gs.GAP)
    return gs.RG + (R + 5 - gs.RG) * g * g * (3 - 2 * g)


def wall_path():
    if "wall" not in G:
        p = skia.Path()
        for i in range(721):
            a = gs.END + 1e-6 + (2 * math.pi - 2e-6) * i / 720
            (p.lineTo if i else p.moveTo)(*pol(a, wall_r(a)))
        p.close()
        G["wall"] = p
    return G["wall"]


def mix(a, b, q):
    return [x + (y - x) * q for x, y in zip(a, b)]


def pol(a, r):
    return math.cos(a) * r, math.sin(a) * r


def arc(c, r, a0, a1, paint):
    c.drawArc(skia.Rect.MakeLTRB(-r, -r, r, r), math.degrees(a0), math.degrees(a1 - a0), False, paint)


def bar_picture(j):
    """la barre, dessinée une fois à l'horizontale : fond sombre rempli de code, bord néon"""
    rng = np.random.default_rng(100)
    rec = skia.PictureRecorder()
    c = rec.beginRecording(skia.Rect.MakeLTRB(-60, -60, R + 20, 60))
    w = gs.BW
    c.drawRoundRect(skia.Rect.MakeLTRB(0, -w, gs.BR + w, w), w, w, line((0, 0, 0), 9))
    c.drawRoundRect(skia.Rect.MakeLTRB(0, -w, gs.BR + w, w), w, w, fill(DEEP))
    f = font(22)
    for i, x in enumerate(np.arange(48, gs.BR - 2, 17.0)):
        ch, on = GLYPHS[(int(rng.integers(1000)) + (j if rng.random() < 0.35 else 0)) % len(GLYPHS)], rng.random()
        c.drawString(ch, float(x) - 6, 8, f, fill(NEON, 255 if on < 0.6 else 150))
    c.drawRoundRect(skia.Rect.MakeLTRB(3, -w + 3, gs.BR + w - 3, w - 3), w - 3, w - 3, line(HOT, 6))
    c.drawCircle(0, 0, gs.HUB - 3, fill(DEEP))
    c.drawCircle(0, 0, gs.HUB - 3, line(HOT, 7))
    c.drawCircle(0, 0, 9, fill(HOT))
    return rec.finishRecordingAsPicture()


def draw_bar(c, t, tv, scale=1.0):
    c.save()
    c.scale(scale, scale)
    c.rotate(math.degrees(gs.bar_angle(t)))
    c.drawPicture(G["bar"][int(tv * 8) % 4])
    c.restore()


def draw_lane(c, t, hot=0.0):
    """couloir : rail, flèches qui avancent vers le pique, puis le pique dans son bloc"""
    f = font(26)
    step = math.radians(6.5)
    ph = (t * 0.55 * gs.BELT / gs.RL) % step
    k = gs.START - 0.12 + ph
    while k < gs.TIP - 0.05:
        x, y = pol(k, gs.RL)
        c.save()
        c.translate(x, y)
        c.rotate(math.degrees(k) + 90)
        c.drawString(">", -9, 11, f, fill(NEON, 120))
        c.restore()
        k += step
    arc(c, gs.RG, gs.START, gs.TIP - 0.10, line(NEON, 2 * gs.GT))
    draw_spike(c, hot)


def draw_spike(c, hot=0.0):
    rm = (R + gs.RG) / 2 + 5
    hw = (R - gs.RG) / 2 + 6
    c.save()
    c.rotate(math.degrees(gs.TIP))
    base = gs.TIP + gs.SPIKE * 0.72 - gs.TIP
    end = gs.END - gs.TIP
    p = skia.Path()                                            # bloc
    p.arcTo(skia.Rect.MakeLTRB(-rm - hw, -rm - hw, rm + hw, rm + hw), math.degrees(base), math.degrees(end - base), True)
    p.arcTo(skia.Rect.MakeLTRB(-rm + hw, -rm + hw, rm - hw, rm - hw), math.degrees(end), -math.degrees(end - base), False)
    p.close()
    c.drawPath(p, fill(DEEP))
    c.drawPath(p, line(NEON, 7))
    q = skia.Path()                                            # pique
    q.moveTo(*pol(-0.012, gs.RL))
    q.lineTo(*pol(base, rm + hw - 3))
    q.lineTo(*pol(base, rm - hw + 3))
    q.close()
    c.drawPath(q, line((0, 0, 0), 9))
    c.drawPath(q, fill(mix(HOT, (255, 255, 255), hot)))
    c.restore()


def draw_gauge(c, share, scale=1.0, hot=0.0):
    """graduations autour de l'arène : elles s'allument depuis le bas et se rejoignent en haut à la fin"""
    n = 60
    lit = share * n
    for j in range(n):
        for side in (-1, 1):
            a = math.pi / 2 + side * (j + 0.5) * math.pi / n
            on = j < lit
            r0, r1 = (R + 24) * scale, (R + (46 if j % 5 == 0 else 38)) * scale
            c.drawLine(*pol(a, r0), *pol(a, r1), line(mix(NEON, HOT, hot) if on else DIM, 8 if on else 5))


def draw_balls(c, P, age=None, V=None, cr=None):
    """billes unies cernées de noir ; celles qui viennent de naître sont chauffées à blanc et grandissent vite"""
    r = gs.RAD
    ages = np.full(len(P), 9.0) if age is None else age
    if V is not None:
        sp = np.hypot(V[:, 0], V[:, 1])
        for j in np.nonzero((sp > 7) & (ages < 0.5))[0].tolist():
            x, y = P[j].tolist()
            c.drawLine(x, y, x - float(V[j, 0]) * 3, y - float(V[j, 1]) * 3, line(NEON, r * 0.8, 110))
    for j, (x, y) in enumerate(P.tolist()):
        a = float(ages[j])
        k = min(1.0, 0.6 + a / 0.2)
        h = max(0.0, 1 - a / 0.28)
        c.drawCircle(x, y, r * k, fill((0, 0, 0)))
        c.drawCircle(x, y, (r - 2.4) * k, fill(mix(NEON, HOT, h) if h else NEON))
        q = 0.0 if cr is None else float(cr[j])
        if q > 0:                                              # craquelures : elles partent du pique et traversent la bille
            c.save()
            c.translate(x, y)
            c.rotate(math.degrees(math.atan2(y, x)) + 90)
            c.scale(r / 26, r / 26)
            for pts in (((26, 0), (9, 6), (-3, -5), (-13, 4), (-26, 0)), ((9, 6), (3, 15), (-5, 23)), ((-3, -5), (4, -14), (-2, -23))):
                p = skia.Path()
                p.moveTo(*pts[0])
                m = 1 + q * (len(pts) - 1)
                for i in range(1, len(pts)):
                    s = min(1.0, m - i)
                    if s > 0:
                        p.lineTo(pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * s, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * s)
                c.drawPath(p, line((0, 0, 0), 6))
            c.restore()


def camera(c, tv, D):
    """place le dessin ; de près sur le pique au début et à la fin, de loin le reste du temps"""
    s = (tv - ZOOM_T0) / (ZOOM_T1 - ZOOM_T0) if tv < D / 2 else (D - tv) / ZOOM_BACK
    s = min(1.0, max(0.0, s))
    s = s * s * s * (s * (6 * s - 15) + 10)
    z = ZOOM ** (1 - s)
    fx, fy = 0.0, -gs.RL + 60                                  # le point visé glisse du pique au centre de l'arène
    c.translate(CX, (CY - 95) * (1 - s) + CY * s)
    c.scale(z, z)
    c.translate(-fx * (1 - s), -fy * (1 - s))


def back(x):
    x = min(1.0, max(0.0, x))
    return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2


def draw_rain(c, tv, D):
    """pluie de caractères en fond, très sombre ; chaque colonne fait un nombre entier de tours par boucle"""
    step, span = 46.0, 1920 + 46.0 * 22
    f = font(34)
    for x, ph, turns, n, glyphs in G["rain"]:
        head = ((ph + turns * tv / D) % 1.0) * span
        row = int(head // step)
        for j in range(n):
            y = (row - j) * step
            if -10 < y < H + 40:
                q = (1 - j / n) ** 1.3
                c.drawString(GLYPHS[glyphs[(row - j) % 64]], x - 10, y, f, fill(NEON, 120 if j == 0 else 62 * q))


def frame(f):
    """dessine l'image f et renvoie le tableau BGRA (H, W, 4)"""
    tl = G["tl"]
    f = int(f) % tl.nf
    tv, ts = f / FPS, tl.sim_time(f)
    ea = tv - tl.boom                                          # temps depuis l'explosion
    ra = tv - (tl.D - REFORM_S)                                # temps depuis le début de la reformation
    cnt = tl.count(f)
    heat = cnt / len(tl.ht)
    share = float(np.interp(min(ts * FPS, tl.ns - 1), np.arange(tl.ns), tl.n)) / tl.n[-1]
    share0 = tl.n0 / tl.n[-1]
    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    draw_rain(c, tv, tl.D)
    shake = 0.0
    c.save()
    camera(c, tv, tl.D)
    last = [(ts - tl.ht[i], float(tl.power[i]), i in tl.big or i == 0) for i in range(max(0, cnt - 12), cnt) if ts - tl.ht[i] < 1.0]
    if ea < 0:
        slow = max(0, f - tl.full) / SLOW_F                    # tension avant l'explosion
        flash = max([math.exp(-14 * a) * min(1, p) for a, p, _ in last] + [0.0])
        pulse = max([math.exp(-7 * a) for a, _, b in last if b] + [0.0])
        shake = 26 * slow + max([(15 if b else 4 * p) * math.exp(-10 * a) for a, p, b in last] + [0.0]) + 2.5 * max(0, heat - 0.6)
        rs = 1 + 0.015 * pulse + 0.035 * slow
        c.scale(rs, rs)
        c.drawPath(wall_path(), fill((0, 0, 0)))
        draw_gauge(c, share, 1.0, min(1.0, pulse + slow))
        draw_lane(c, ts, flash)
        i0 = min(int(ts * FPS + 1e-6), tl.ns - 1)
        P, ids, cr = tl.at(i0)
        V = np.zeros_like(P)
        if i0:
            Pp, idp, _ = tl.at(i0 - 1)
            _, ia, ib = np.intersect1d(ids, idp, return_indices=True)
            V[ia] = P[ia] - Pp[ib]
        P = P + tl.noise[(f + ids) % tl.nf] * 5 * slow
        draw_balls(c, P, ts - tl.born[ids], V, cr)
        draw_spike(c, flash)
        draw_bar(c, ts, tv)
        hx, hy = pol(gs.TIP, gs.RL)
        for a, p, b in last:                                   # onde au bout du pique
            life = 0.45 if b else 0.22
            if a < life and p > 0.3:
                q = 1 - a / life
                c.drawCircle(hx, hy, 30 + (900 if b else 330) * a, line(HOT if b else NEON, (11 if b else 7) * q))
        s = tl.sp
        for j in np.nonzero((s["t"] <= ts) & (ts - s["t"] < s["life"]))[0].tolist():
            a = ts - s["t"][j]
            q = 1 - a / s["life"][j]
            x, y = float(s["x"][j] + s["vx"][j] * a), float(s["y"][j] + s["vy"][j] * a)
            tail = float(x - s["vx"][j] * 0.022), float(y - s["vy"][j] * 0.022)
            w = float(s["w"][j]) * q
            c.drawLine(x, y, *tail, line((0, 0, 0), w + 4))    # cerne noir, visible sur les billes
            c.drawLine(x, y, *tail, line(HOT, w))
        for t, x, y, vx, vy, life, ch, size in tl.chars:       # caractères éjectés
            a = ts - t
            if 0 <= a < life:
                x, y = x + vx * a, y + vy * a + 500 * a * a
                c.drawString(ch, x - size * 0.3, y + size * 0.36, font(round(size)), fill(NEON, 255 * min(1.0, 2 - 2 * a / life)))
        c.drawPath(wall_path(), line(mix(NEON, HOT, min(1.0, pulse + slow)), 10 + 5 * pulse + 6 * heat))
        for lim, pts in tl.cracks:
            if cnt >= lim:
                p = skia.Path()
                p.moveTo(*pts[0])
                for x, y in pts[1:6 if cnt > lim + 15 else 4]:
                    p.lineTo(x, y)
                c.drawPath(p, line(NEON, 6))
    else:
        shake = 55 * math.exp(-4 * ea)
        drag = (1 - math.exp(-1.6 * ea)) / 1.6
        fade = float(np.clip((1.35 - ea) / 0.6, 0, 1))
        if fade > 0:
            for sp, wd in ((2300, 34), (1500, 22), (900, 16)):
                q = 1 - ea / 0.9
                if q > 0:
                    c.drawCircle(0, 0, 120 + sp * ea, line(NEON, wd * q))
            n = 0
            b0 = gs.bar_angle((tl.ns - 1) / FPS)
            for j in range(4):                                 # éclats de la barre
                d = tl.sh_v[n] * 0.6 * drag
                c.save()
                c.translate(*pol(b0 + (j - 1.5) * 0.25, 60 + 90 * j + d))
                c.rotate(math.degrees(b0 + tl.sh_w[n] * ea))
                c.scale(fade, fade)
                c.drawRoundRect(skia.Rect.MakeLTRB(-42, -13, 42, 13), 8, 8, fill(DEEP))
                c.drawRoundRect(skia.Rect.MakeLTRB(-42, -13, 42, 13), 8, 8, line(NEON, 7))
                c.restore()
                n += 1
            for ring, rr, span in ((40, R, 2 * math.pi), (16, gs.RG, gs.LANE)):      # éclats de la paroi et du rail
                for j in range(ring):
                    b = gs.START + (j + 0.5) * span / ring
                    d = tl.sh_v[n] * drag
                    c.save()
                    c.translate(*pol(b, rr + d))
                    c.rotate(math.degrees(b + tl.sh_w[n] * ea))
                    c.drawLine(0, -28 * fade, 0, 28 * fade, line(NEON, 12 * fade + 1))
                    c.restore()
                    n += 1
            P, _, _ = tl.at(tl.ns - 1)
            Q = P + tl.ex_v * drag
            on = (np.abs(Q[:, 0]) < 640) & (Q[:, 1] > -1100) & (Q[:, 1] < 1000)
            h = math.exp(-4 * ea)
            for j in np.nonzero(on)[0].tolist():
                x, y = Q[j].tolist()
                vx, vy = (tl.ex_v[j] * math.exp(-1.6 * ea) * 0.03).tolist()
                c.drawLine(x, y, x - vx, y - vy, line(NEON, gs.RAD * fade, 110))
                c.drawCircle(x, y, gs.RAD * fade, fill((0, 0, 0)))
                c.drawCircle(x, y, max(0.0, gs.RAD - 2.4) * fade, fill(mix(NEON, HOT, h)))
        if ra >= 0:                                            # retour exact à la première image
            q = back(ra / 0.45)
            tn = tv - tl.D
            if q > 0.01:
                c.save()
                c.scale(q, q)
                c.drawPath(wall_path(), fill((0, 0, 0)))
                draw_gauge(c, share0)
                draw_lane(c, tn)
                c.restore()
            P = tl.at(0)[0]
            V0 = (tl.at(1)[0] - P) * FPS
            for j in range(len(P)):
                k = back((ra - 0.15 - 0.35 * j / tl.n0) / 0.3)
                if k > 0.01:
                    x, y = P[j].tolist()
                    if math.hypot(x, y) > gs.RG:               # dans le couloir : elle suit la paroi
                        a = math.atan2(y, x) + gs.BELT / gs.RL * tn * 0.5 * (1 if tn > -0.12 else 0.12 / -tn)
                        x, y = pol(a, gs.RL)
                    else:
                        x, y = x + float(V0[j, 0]) * tn * 0.3, y + float(V0[j, 1]) * tn * 0.3
                    c.save()
                    c.translate(x, y)
                    c.scale(k, k)
                    draw_balls(c, np.zeros((1, 2)))
                    c.restore()
            if q > 0.01:
                c.save()
                c.scale(q, q)
                draw_spike(c)
                draw_bar(c, tn, tv)
                c.drawPath(wall_path(), line(NEON, 10))
                c.restore()
    c.restore()
    # halo : image réduite, seuillée, floutée, puis ajoutée
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 26, 0) * 1.9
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
    # parasite : des bandes de l'image se décalent pendant les gros chocs et l'explosion
    g = max([(1 - a / 0.13) * (0.45 + 0.5 * heat) for a, _, b in last if b and a < 0.13] + [0.0]) if ea < 0 else max(0.0, 1 - ea / 0.3)
    if g > 0:
        rng = np.random.default_rng(f // 2)
        for _ in range(int(3 + 9 * g)):
            y, h = int(rng.integers(480, 1540)), int(rng.integers(10, 64))
            out[y:y + h] = np.roll(out[y:y + h], int(rng.uniform(-1, 1) * 90 * g), 1)
    # question ou légende, puis compteur de billes piquées
    boom = 0 <= ea and ra < 0
    if boom:
        if (ea * 8) % 1.0 < 0.7:
            text(c, ERROR, CX, 212, 60, HOT, outline=12)
    elif tv < QUESTION_S or ra >= 0:
        text(c, QUESTION, CX, 212, 58, HOT, outline=12)
    else:
        text(c, LABEL, CX, 212, 52, NEON, outline=12)
    pop = max([(0.16 if b else 0.07 * p) * math.exp(-9 * a) for a, p, b in last] + [0.0]) if ea < 0 else 0.2 * math.exp(-3 * ea)
    shown = cnt if ra <= 0 else int(round(cnt * max(0.0, 1 - ra / 0.6)))
    num, z = str(shown), 1 + pop
    adv = font(210).measureText("0")
    x = CX - adv * 0.36                                        # le nombre et son curseur sont centrés ensemble
    text(c, num, x, 372, 210, mix(NEON, HOT, min(1, 5 * pop)), z, outline=12)
    if (tv * round(tl.D) / tl.D) % 1.0 < 0.55:                 # curseur qui clignote une fois par seconde
        x += (len(num) / 2 * adv + 14) * z
        c.drawRect(skia.Rect.MakeXYWH(x, 372 - 77, adv * 0.62, 154), fill(NEON))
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
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="bille_pique_v2.mp4")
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
