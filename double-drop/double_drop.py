#!/usr/bin/env python3
"""
Double Drop : génère une vidéo TikTok verticale (1080x1920) "satisfaisante".

Une balle tombe dans un rectangle rempli de mini barrières. À chaque rebond,
elle en traverse deux fois plus : 1, 2, 4, 8, 16, 32, 64... jusqu'au fond.
Chaque barrière cassée joue une note. Sons 100 % synthétisés.

Dépendances : pip install pygame-ce numpy   +  ffmpeg dans le PATH

Exemples :
    python double_drop.py                          # 12 chutes (1 à 2048), environ 1 min 02
    python double_drop.py --seed 7 --out v2.mp4    # autre trajectoire, autres couleurs, autre musique
    python double_drop.py --bounces 10             # version courte (1 à 512)
    python double_drop.py --speed 1.2              # tout plus rapide
    python double_drop.py --title "It doubles|every bounce"
    python double_drop.py --stills 3,20,50         # images de contrôle, sans vidéo
"""
import argparse
import math
import os
import random
import subprocess
import tempfile
import wave

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import pygame.gfxdraw

# ---------------------------------------------------------------- réglages
W, H = 1080, 1920
FPS = 60
BOX_L, BOX_R, BOX_T, BOX_B = 130, 930, 620, 1540     # rectangle
SURF_Y = 1010                    # hauteur à l'écran de la première barrière intacte
BALL_R = 27
END_HOLD = 2.8
WAKE = 0.30                      # temps que met une barrière cassée à s'ouvrir
# durée de la traversée et écart entre barrières (px), par chute
PLOW_T = [0.10, 0.24, 0.45, 0.80, 1.30, 2.0, 3.0, 4.2, 5.9, 7.7, 9.8, 12.8]
SPACING = [40, 40, 40, 37, 32, 27, 23, 19, 16, 14, 12, 11]

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
GOLD = (255, 215, 90)
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def hsv(h, s, v):
    c = pygame.Color(0)
    c.hsva = ((h % 1.0) * 360, s * 100, v * 100, 100)
    return (c.r, c.g, c.b)


def at(table, k):
    return table[min(k, len(table) - 1)]


# ---------------------------------------------------------------- chronologie
class Timeline:
    """Tout le mouvement est calculé d'avance : même graine = même vidéo."""

    def __init__(self, seed, n_drops, speed):
        rng = random.Random(seed)
        self.n = n_drops
        self.total_bars = 2 ** n_drops - 1
        self.hue0 = 0.52 + (rng.random() if seed else 0.0)
        self.air, self.plow = [], []          # (début, durée, hauteur) / (début, durée, D0, N)
        t, depth = 0.0, 0
        break_t = []
        for k in range(n_drops):
            h = 200 + 120 * min(1, k / 8)
            dur = (0.72 + 0.045 * k) / speed
            if k == n_drops - 1:
                dur *= 1.45                   # suspense avant la dernière chute
                h = 345
            if k == 0:                        # la vidéo démarre en pleine chute
                self.air.append((t - dur / 2, dur, h))
                t += dur / 2
            else:
                self.air.append((t, dur, h))
                t += dur
            N, T = 2 ** k, at(PLOW_T, k) / speed
            self.plow.append((t, T, depth, N))
            u = np.linspace(0, 1, 4001)
            s = self.profile(u)
            break_t.append(t + T * np.interp((np.arange(N) + 0.0) / N, s, u))
            t += T
            depth += N
        self.end = t
        self.duration = t + END_HOLD
        self.break_t = np.concatenate(break_t)
        # trajectoire horizontale : rebonds sur les murs
        self.tx = np.arange(0, self.duration + 0.1, 1 / 240)
        lo, hi = BOX_L + BALL_R + 6, BOX_R - BALL_R - 6
        x, d, xs, k = rng.uniform(lo + 200, hi - 200), rng.choice((-1, 1)), [], 0
        self.wall_hits = []
        v = 260.0
        for ti in self.tx:
            while k < n_drops - 1 and ti >= self.air[k + 1][0]:
                k += 1
                v = 260 + 32 * k + rng.uniform(-60, 90)
                if rng.random() < 0.35:
                    d = -d
            if ti < self.end:
                x += d * v / 240
            if x < lo or x > hi:
                d = 1 if x < lo else -1
                x = min(max(x, lo), hi)
                self.wall_hits.append(float(ti))
            xs.append(x)
        self.xs = np.array(xs)
        self.break_x = np.interp(self.break_t, self.tx, self.xs)

    @staticmethod
    def profile(u):
        return 0.4 * u + 0.6 * u ** 2.1

    def x(self, t):
        return float(np.interp(t, self.tx, self.xs))

    def state(self, t):
        """(chute k, phase, profondeur de la surface, hauteur de la balle au-dessus)"""
        for k in range(self.n):
            p0, pT, D0, N = self.plow[k]
            if t < p0:
                a0, aT, h = self.air[k]
                u = min(1, max(0, (t - a0) / aT))
                return k, "air", float(D0), h * 4 * u * (1 - u)
            if t < p0 + pT:
                return k, "plow", D0 + N * float(self.profile((t - p0) / pT)), 0.0
        return self.n - 1, "end", float(self.total_bars), 0.0


# ---------------------------------------------------------------- audio
SR = 44100


def pluck(freq, dur=0.7, dec=6.0):
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for m, amp, d in ((1, 1.0, 1), (2, 0.35, 1.6), (3.01, 0.16, 2.4), (5.4, 0.06, 5)):
        if freq * m < 15000:
            out += amp * np.sin(2 * np.pi * freq * m * t) * np.exp(-t * dec * d)
    return out * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.02)


def thump(power):
    dur = 0.5 + 0.7 * power
    t = np.arange(int(SR * dur)) / SR
    f = 48 + (150 + 60 * power) * np.exp(-t * 26)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (9 - 5 * power))
    n = np.random.default_rng(3).standard_normal(len(t)) * np.exp(-t * 90) * 0.25
    return (body + n) * np.minimum(1, (dur - t) / 0.03)


def add(buf, sig, t):
    i = int(t * SR)
    if i < 0 or i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]


PROGS = [  # suites d'accords (demi-tons depuis le la)
    [(0, 3, 7, 10), (-4, 0, 3, 7), (3, 7, 10, 14), (-2, 2, 5, 10)],
    [(0, 3, 7, 12), (5, 8, 12, 15), (-4, 0, 3, 8), (-2, 2, 5, 8)],
    [(3, 7, 10, 14), (-2, 2, 5, 9), (0, 3, 7, 10), (-4, 0, 3, 7)],
]


def build_audio(tl, seed, path):
    buf = np.zeros(int(SR * (tl.duration + 2)))
    low = np.zeros_like(buf)
    prog = PROGS[seed % len(PROGS)]
    key = 220.0 * 2 ** ((seed * 5 % 7 - 3) / 12 if seed else 0)
    cache = {}

    def note(semi):
        if semi not in cache:
            cache[semi] = pluck(key * 2 ** (semi / 12), dec=5 + max(0, semi) * 0.12)
        return cache[semi]

    tick_n = int(SR * 0.012)
    tick = np.random.default_rng(5).standard_normal(tick_n) * np.exp(-np.arange(tick_n) / SR * 500)
    for k in range(tl.n):
        p0, pT, D0, N = tl.plow[k]
        chord_i = 0
        last = tick_last = -1.0
        idx = 0
        for i in range(N):
            tb = tl.break_t[D0 + i]
            u = (tb - p0) / pT
            if tb - tick_last > 1 / 45:
                add(buf, tick * (0.10 + 0.08 * u), tb)
                tick_last = tb
            if tb - last < 1 / (13 + 7 * u):  # au-delà, les notes se confondent
                continue
            last = tb
            chord_i = k + int((tb - p0) / 1.6)          # l'harmonie avance pendant les longues chutes
            ch = prog[chord_i % 4]
            wave_pos = idx % 14
            step = (wave_pos if wave_pos <= 7 else 14 - wave_pos) + int(u * 5)
            semi = ch[step % 4] + 12 * (step // 4)
            add(buf, note(semi) * (0.20 + 0.08 * u), tb)
            idx += 1
        # nappe et montée pendant les longues traversées
        if pT > 1.5:
            n = int(SR * pT)
            t = np.arange(n) / SR
            env = np.minimum(1, t / 0.3) * np.minimum(1, (pT - t) / 0.05)
            nap = np.zeros(n)
            for c in range(int(pT / 1.6) + 1):
                a, b = int(c * 1.6 * SR), min(n, int((c + 1) * 1.6 * SR))
                if a >= b:
                    break
                tt = t[a:b]
                seg = sum(np.sin(2 * np.pi * key / 2 * 2 ** (s / 12) * tt) for s in prog[(k + c) % 4])
                L = b - a
                e = np.minimum(1, np.arange(L) / (0.04 * SR)) * np.minimum(1, (L - np.arange(L)) / (0.04 * SR))
                nap[a:b] += seg * e
            add(low, nap * env * 0.045, p0)
            f = 90 + 500 * (t / pT) ** 2
            rise = np.sin(2 * np.pi * np.cumsum(f) / SR) * (t / pT) ** 2 * env
            add(low, rise * 0.05 * min(1, k / 8), p0)
        # impact du rebond, de plus en plus lourd
        power = (k + 1) / tl.n
        add(low, thump(power) * (0.35 + 0.55 * power), p0 + pT)
        ch = prog[(chord_i + 1) % 4]
        for j, s in enumerate(ch):
            add(buf, pluck(key * 2 ** (s / 12), dur=1.4, dec=3) * (0.10 + 0.08 * power), p0 + pT + j * 0.012)
    for th in tl.wall_hits:
        add(buf, pluck(key * 2, dur=0.15, dec=30) * 0.05, th)
    for j, s in enumerate((0, 3, 7, 12, 15, 19, 24, 27, 31, 36)):
        add(buf, pluck(key * 2 ** (s / 12), dur=2.8, dec=1.6) * 0.22, tl.end + 0.05 + j * 0.06)
    # réverbération par convolution FFT (les graves restent secs)
    ir_len = int(SR * 1.2)
    tt = np.arange(ir_len) / SR
    nfft = 1 << (len(buf) + ir_len).bit_length()
    spec = np.fft.rfft(buf, nfft)
    chans = []
    for s in (7, 8):
        ir = np.random.default_rng(s).standard_normal(ir_len) * np.exp(-tt * 5) * 0.03
        ir[0] = 1.0
        chans.append(np.fft.irfft(spec * np.fft.rfft(ir, nfft), nfft)[: len(buf)] + low)
    st = np.stack(chans, 1)[: int(SR * tl.duration)]
    st = np.tanh(st / np.percentile(np.abs(st), 99.9) * 0.95) * 0.88
    fade = int(SR * 0.5)
    st[-fade:] *= np.linspace(1, 0, fade)[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- rendu
def load_font(size):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return pygame.font.Font(f, size)
    return pygame.font.Font(None, int(size * 1.3))


_text_cache = {}


def text(font, txt, color=(255, 255, 255), outline=6):
    key = (id(font), txt, color, outline)
    if key in _text_cache:
        return _text_cache[key]
    base = font.render(txt, True, color)
    surf = pygame.Surface((base.get_width() + outline * 2, base.get_height() + outline * 2), pygame.SRCALPHA)
    sh = font.render(txt, True, (0, 0, 0))
    for j in range(20):
        a = j / 20 * 2 * math.pi
        surf.blit(sh, (outline + math.cos(a) * outline, outline + math.sin(a) * outline))
    surf.blit(base, (outline, outline))
    if len(_text_cache) > 400:
        _text_cache.clear()
    _text_cache[key] = surf
    return surf


def blit_center(dst, s, cx, cy, scale=1.0):
    if abs(scale - 1) > 0.01:
        s = pygame.transform.smoothscale_by(s, max(0.05, scale))
    dst.blit(s, (int(cx - s.get_width() / 2), int(cy - s.get_height() / 2)))


class BarField:
    """Barrières pleine largeur : chaque ligne de l'écran est calculée à partir
    d'une intégrale exacte, ce qui donne antialiasing et flou de mouvement."""
    HUES = 720

    def __init__(self, tl):
        self.tl = tl
        self.lut = np.array([hsv(i / self.HUES, 0.72, 1) for i in range(self.HUES)], np.float32)
        self.cols = np.arange(BOX_L, BOX_R)[None, :]

    def hue(self, d):
        return self.tl.hue0 + np.sqrt(np.maximum(d, 0) + 4) * 0.02 + np.asarray(d) * 0.009

    def color(self, d):
        return tuple(int(c) for c in self.lut[int(self.hue(d) * self.HUES) % self.HUES])

    @staticmethod
    def cover(d, duty):
        """intégrale de 0 à d du motif : une barrière occupe [i, i + duty]"""
        fl = np.floor(d)
        return fl * duty + np.minimum(d - fl, duty)

    def draw(self, screen, glow_rows, t, cam, prev_cam, sp, broken):
        tl = self.tl
        ys = np.arange(BOX_T, BOX_B)
        d0 = cam + (ys - SURF_Y) / sp
        smear = min(cam - prev_cam, 60.0) * 0.6
        duty = 0.42
        a, b = d0 - smear, d0 + 1 / sp
        cov = (self.cover(b, duty) - self.cover(a, duty)) / (b - a)
        cov = np.where((d0 >= 0) & (d0 < tl.total_bars), cov, 0)
        col = self.lut[(self.hue(np.floor(d0)) * self.HUES).astype(int) % self.HUES] * cov[:, None]
        # sillage en V : les barrières cassées s'ouvrent depuis la balle
        i = np.clip(np.floor(d0).astype(int), 0, tl.total_bars - 1)
        bt = tl.break_t[i]
        is_broken = i < broken
        age = np.where(is_broken, t - bt, -1.0)
        vis = (age < WAKE) & (d0 > -1)
        gap = np.where(is_broken, 30 + (np.maximum(age, 0) / WAKE) ** 1.3 * 800, 0)
        fade = np.where(is_broken, np.clip(1 - age / WAKE, 0, 1) ** 0.6, 1)
        col = (col * fade[:, None] * vis[:, None]).astype(np.uint8)
        img = np.repeat(col[:, None, :], BOX_R - BOX_L, 1)
        rows = np.nonzero(is_broken & vis)[0]
        if len(rows):
            m = np.abs(self.cols - tl.break_x[i[rows]][:, None]) < gap[rows][:, None]
            sub = img[rows]
            sub[m] = 0
            img[rows] = sub
        px = pygame.surfarray.pixels3d(screen)
        reg = px[BOX_L:BOX_R, BOX_T:BOX_B]
        np.maximum(reg, img.transpose(1, 0, 2), out=reg)
        del reg, px


def render(tl, title, seed, out, preview=False, stills=None):
    pygame.font.init()
    n_frames = int(tl.duration * FPS)
    print(f"{tl.n} chutes, {tl.total_bars} barrières, {tl.duration:.1f} s, {n_frames} images", flush=True)
    ff = None
    if stills is None:
        wav = os.path.join(tempfile.mkdtemp(), "audio.wav")
        build_audio(tl, seed, wav)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
             "-c:v", "libx264", "-preset", "veryfast" if preview else "medium",
             "-crf", "24" if preview else "18", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
            stdin=subprocess.PIPE)

    screen = pygame.Surface((W, H), 0, 24)
    bg = pygame.Surface((W, H), 0, 24)
    for y in range(H):
        q = y / H
        bg.fill(tuple(int(a + (b - a) * q) for a, b in zip(BG_TOP, BG_BOT)), (0, y, W, 1))
    f_title, f_num, f_small, f_left = load_font(70), load_font(170), load_font(46), load_font(60)
    f_x2 = load_font(110)
    y = 215
    for ln in title.split("|"):
        s = text(f_title, ln)
        bg.blit(s, (W // 2 - s.get_width() // 2, y))
        y += s.get_height() - 12

    field = BarField(tl)
    # jauge : tout le rectangle vu de loin
    gx, gw = 74, 22
    gauge = pygame.Surface((gw, BOX_B - BOX_T), 0, 24)
    for yy in range(BOX_B - BOX_T):
        gauge.fill(hsv(tl.hue0 + 0.9 * yy / (BOX_B - BOX_T), 0.72, 1), (0, yy, gw, 1))

    GS = 4
    glow = pygame.Surface((W // GS, H // GS), 0, 24)
    rng = random.Random(seed + 99)
    parts = []            # x, y, vx, vy, vie, vie max, couleur, taille
    popups = []           # x, y, âge, texte
    trail, shocks = [], []
    cam, sp = 0.0, float(SPACING[0])
    broken = 0
    shake = flash = 0.0
    num_pop = 0.0
    prev_k, prev_phase = 0, "air"
    fall_y = fall_v = 0.0
    dt = 1 / FPS

    def burst(x, y, n, col, vmin, vmax, up=0.0, life=(0.4, 0.9), size=(3, 7), cone=None):
        for _ in range(n):
            a = rng.uniform(0, 2 * math.pi) if cone is None else -math.pi / 2 + rng.uniform(-cone, cone)
            v = rng.uniform(vmin, vmax)
            L = rng.uniform(*life)
            parts.append([x, y, math.cos(a) * v, math.sin(a) * v - up, L, L, col or hsv(rng.random(), .7, 1),
                          rng.uniform(*size)])

    for frame in range(n_frames):
        t = frame * dt
        k, phase, depth, hgt = tl.state(t)
        bx = tl.x(t)
        ended = phase == "end"
        # --- caméra : suit la surface et dézoome peu à peu
        prev_cam = cam
        sp += (at(SPACING, k) - sp) * (1 - math.exp(-dt * 2.2))
        cam += (depth - cam) * (1 - math.exp(-dt * 7))
        cam = max(cam, depth - 150 / sp)
        surf_y = SURF_Y + (depth - cam) * sp
        by = surf_y - BALL_R - hgt
        new_broken = tl.total_bars if ended else int(np.searchsorted(tl.break_t, t, "right"))

        # --- barrières cassées pendant cette image
        nb = new_broken - broken
        if nb > 0:
            for _ in range(min(9, 2 + nb * 3)):
                i = rng.randrange(broken, new_broken)
                a = rng.choice((-1, 1))
                L = rng.uniform(0.35, 0.8)
                parts.append([bx + a * rng.uniform(10, 40), surf_y, a * rng.uniform(80, 520),
                              -rng.uniform(150, 750), L, L, field.color(i), rng.uniform(3, 7)])
            shake = max(shake, 1.0 + 3.5 * min(1, nb / 5))
        broken = new_broken
        # --- rebond
        if prev_phase == "plow" and (k != prev_k or ended):
            power = (prev_k + 1) / tl.n
            shake = 7 + 15 * power
            flash = 0.12 + 0.3 * power
            num_pop = 1.0
            col = field.color(depth)
            shocks.append([bx, surf_y, 20.0, 1.0, col])
            burst(bx, surf_y, int(14 + 40 * power), col, 200, 500 + 600 * power, 100, cone=1.35)
            if ended:
                for _ in range(3):
                    shocks.append([bx, surf_y, rng.uniform(10, 160), 1.0, GOLD])
                burst(bx, surf_y, 320, None, 200, 1500, 450, (1.2, 2.8), (4, 10))
                for xx in range(BOX_L, BOX_R, 14):
                    burst(xx, surf_y, 2, GOLD, 60, 500, 100, (0.7, 1.5), (4, 9))
                flash, shake = 0.9, 30
                fall_v = 700.0
            else:
                popups.append([min(max(bx, 260), 800), surf_y - 90, 0.0, "x2"])
        prev_k, prev_phase = k, phase
        if ended:                           # la balle perce le fond et tombe hors du cadre
            fall_v += 2600 * dt
            fall_y += fall_v * dt
            by += fall_y

        shake *= math.exp(-dt * 9)
        flash *= math.exp(-dt * 6)
        num_pop *= math.exp(-dt * 7)
        ox, oy = rng.uniform(-shake, shake), rng.uniform(-shake, shake)

        # état physique des particules
        for p in parts:
            p[4] -= dt
            p[3] += 1700 * dt
            p[0] += p[2] * dt
            p[1] += p[3] * dt - (cam - prev_cam) * sp * 0.25
        parts = [p for p in parts if p[4] > 0][-900:]
        for s in shocks:
            s[2] += 1100 * dt
            s[3] -= dt * 1.8
        shocks = [s for s in shocks if s[3] > 0]
        for p in popups:
            p[2] += dt
        popups = [p for p in popups if p[2] < 0.7]
        trail = [(x, yy - (cam - prev_cam) * sp * 0.6) for x, yy in trail][-13:] + [(bx, by)]
        if stills is not None and frame not in stills:
            continue

        # --- dessin
        screen.blit(bg, (0, 0))
        screen.fill((5, 4, 14), (BOX_L, BOX_T, BOX_R - BOX_L, BOX_B - BOX_T))
        field.draw(screen, None, t, cam, prev_cam, sp, broken)
        ball_col = field.color(depth)
        box_clip = pygame.Rect(BOX_L, BOX_T, BOX_R - BOX_L, BOX_B - BOX_T)
        # fond doré du rectangle
        fy = SURF_Y + (tl.total_bars - cam) * sp
        if not ended and fy < BOX_B:
            screen.set_clip(box_clip)
            screen.fill(GOLD, (BOX_L, int(fy), BOX_R - BOX_L, 26))
            screen.set_clip(None)
        glow.fill((0, 0, 0))
        glow.blit(pygame.transform.smoothscale(screen.subsurface(box_clip), (box_clip.w // GS, box_clip.h // GS)),
                  (BOX_L // GS, BOX_T // GS))
        glow.fill((105, 105, 105), special_flags=pygame.BLEND_MULT)

        if not ended:
            pygame.draw.rect(screen, (225, 225, 245), box_clip.inflate(12, 12), 6, 10)
        else:                               # le fond est percé
            for x in (BOX_L - 6, BOX_R):
                screen.fill((225, 225, 245), (x, BOX_T - 6, 6, BOX_B - BOX_T + 6))
            screen.fill((225, 225, 245), (BOX_L - 6, BOX_T - 6, BOX_R - BOX_L + 12, 6))

        # jauge à gauche
        gh = BOX_B - BOX_T
        done = int(gh * min(1, depth / tl.total_bars))
        screen.fill((28, 26, 46), (gx, BOX_T, gw, gh))
        screen.blit(gauge, (gx, BOX_T + done), (0, done, gw, gh - done))
        pygame.draw.circle(screen, (255, 255, 255), (gx + gw // 2, BOX_T + done), 17)
        pygame.draw.circle(screen, ball_col, (gx + gw // 2, BOX_T + done), 17, 4)

        for x, yy, r, life, c in shocks:
            cc = tuple(int(ch * life) for ch in c)
            pygame.draw.circle(screen, cc, (int(x), int(yy)), int(r), max(1, int(7 * life)))
            pygame.draw.circle(glow, cc, (int(x / GS), int(yy / GS)), int(r / GS), 2)
        for x, yy, vx, vy, life, mx, c, size in parts:
            q = life / mx
            z = max(2, int(size * 2 * (0.4 + 0.6 * q)))
            screen.fill(tuple(int(ch * min(1, q * 1.6)) for ch in c), (int(x - z / 2), int(yy - z / 2), z, z))

        for j, (x, yy) in enumerate(trail[:-1]):
            q = (j + 1) / len(trail)
            if yy > BOX_T - 40:
                pygame.draw.circle(screen, tuple(int(ch * q * 0.7) for ch in ball_col), (int(x), int(yy)),
                                   max(1, int(BALL_R * q * 0.9)))
        if by < H + 60:
            X, Y = int(bx), int(by)
            for r, c in ((BALL_R, ball_col), (BALL_R - 6, (255, 255, 255))):
                pygame.gfxdraw.filled_circle(screen, X, Y, r, c)
                pygame.gfxdraw.aacircle(screen, X, Y, r, c)
            pygame.draw.circle(glow, ball_col, (X // GS, Y // GS), BALL_R * 2 // GS + 2)

        g = pygame.transform.smoothscale(pygame.transform.gaussian_blur(glow, 6), (W, H))
        screen.blit(g, (0, 0), special_flags=pygame.BLEND_ADD)
        if flash > 0.01:
            screen.fill((int(85 * flash),) * 3, special_flags=pygame.BLEND_ADD)
        if shake > 0.6:
            cp = screen.copy()
            screen.blit(cp, (int(ox), int(oy)))

        # --- textes
        pastel = tuple(int(c * 0.5 + 127) for c in ball_col)
        if ended:
            q = min(1, (t - tl.end) / 0.25)
            blit_center(screen, text(f_num, f"{tl.total_bars:,}", GOLD, 8), W // 2, 500, 1 + 0.35 * num_pop)
            blit_center(screen, text(f_left, "ALL DESTROYED!", (255, 255, 255), 6), W // 2, 1000, 0.3 + 1.1 * q)
        else:
            blit_center(screen, text(f_num, f"{2 ** k:,}", pastel, 8), W // 2, 500, 1 + 0.35 * num_pop)
        for x, yy, age, s in popups:
            blit_center(screen, text(f_x2, s, (255, 255, 255), 7), x, yy - 150 * age,
                        min(1, age / 0.1) * min(1, (0.7 - age) / 0.15))
        left = tl.total_bars - broken
        blit_center(screen, text(f_left, f"BARRIERS LEFT: {left:,}", pastel if left else GOLD, 5), W // 2, 1608)

        if stills is not None:
            pygame.image.save(screen, f"still_{frame:05d}.jpg")
            continue
        ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
        if frame % 600 == 0:
            print(f"  image {frame}/{n_frames}", flush=True)
    if ff:
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg a échoué")
        print("Vidéo écrite :", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bounces", type=int, default=12, help="nombre de chutes (12 = de 1 à 2048)")
    ap.add_argument("--seed", type=int, default=0, help="change trajectoire, couleurs et musique")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--title", default="Every bounce breaks|2x more barriers")
    ap.add_argument("--out", default="double_drop.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--stills", default=None, help="secondes à capturer en JPG, séparées par des virgules")
    a = ap.parse_args()
    if not 2 <= a.bounces <= 14:
        ap.error("--bounces doit être entre 2 et 14")
    tl = Timeline(a.seed, a.bounces, a.speed)
    st = {int(float(s) * FPS) for s in a.stills.split(",")} if a.stills else None
    render(tl, a.title, a.seed, a.out, a.preview, st)


if __name__ == "__main__":
    main()
