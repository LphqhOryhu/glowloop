#!/usr/bin/env python3
"""
Merge Drop : génère une vidéo verticale (1080x1920) de fusion façon 2048.

Des balles numérotées tombent sans arrêt. Deux balles identiques qui se
touchent fusionnent (2+2=4, 4+4=8, ...). Plus la balle créée est grosse, plus
le son est grave, jusqu'au boum final. La fin vide la boîte, donc la vidéo
boucle proprement sur son début. Sons 100 % synthétisés.

Le script simule plusieurs parties et garde la mieux rythmée.

Dépendances : pip install pymunk pygame-ce numpy   +  ffmpeg dans le PATH

Exemples :
    python merge_drop.py                            # cherche une partie puis rend la vidéo
    python merge_drop.py --start 1000 --out v2.mp4  # une autre vidéo
    python merge_drop.py --seed 42                  # refait exactement cette partie
    python merge_drop.py --short --out court.mp4    # environ 40 s, démarre boîte pleine sur une grosse fusion
    python merge_drop.py --goal 1024 --min 30 --max 45
    python merge_drop.py --title "Every merge gets deeper|Can it reach 2048?"
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import wave
from bisect import bisect_right
from multiprocessing import Pool

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import pymunk

# ---------------------------------------------------------------- réglages
W, H = 1080, 1920
FPS = 60
STEP = 240                          # pas physiques par seconde
REC = 120                           # images enregistrées par seconde simulée
BOX_L, BOX_R, BOX_T, BOX_B = 90, 990, 610, 1530
WALL = 10
GRAVITY = 2600.0
R1, RGROW = 31.0, 1.20             # rayon de la balle "2", facteur par niveau
MAGNET = 5200.0                     # attraction entre balles identiques proches
COOLDOWN = 0.13                     # délai avant qu'une balle puisse refusionner
GROW = 0.12                         # durée du gonflement après fusion
SLOW_BEFORE, SLOW_AFTER, SLOW = 0.42, 0.06, 0.28     # ralenti autour de la fusion finale
END_BALL = 2.6                      # la balle finale reste seule, puis éclate
END_HOLD = 3.3
SHORT_END = (1.5, 1.85)             # mêmes durées pour la version courte
HOOK = 0.35                         # version courte : la grosse fusion arrive à 0,35 s
SPAWN_Y = 480                       # les balles apparaissent sous l'échelle des paliers

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
# une couleur par niveau, du froid au chaud
COLORS = [None, (60, 225, 255), (55, 140, 255), (105, 85, 255), (180, 70, 255),
          (255, 70, 225), (255, 60, 125), (255, 75, 60), (255, 140, 40),
          (255, 205, 45), (120, 255, 80), (255, 245, 215)]


def radius(level):
    return R1 * RGROW ** (level - 1)


# ---------------------------------------------------------------- physique
class Ball:
    __slots__ = ("id", "level", "body", "shape", "born", "r0", "merged")


def simulate(seed, goal, max_time, record=False, end=(END_BALL, END_HOLD)):
    """Renvoie un dict : events, t_final (ou None), frames si record."""
    rng = random.Random(seed)
    sp = pymunk.Space()
    sp.gravity = (0, GRAVITY)
    sp.iterations = 20
    for a, b in (((BOX_L - 30, BOX_B + 30), (BOX_R + 30, BOX_B + 30)),
                 ((BOX_L - 30, -3000), (BOX_L - 30, BOX_B + 30)),
                 ((BOX_R + 30, -3000), (BOX_R + 30, BOX_B + 30))):
        s = pymunk.Segment(sp.static_body, a, b, 30)
        s.friction, s.elasticity = 0.4, 0.25
        sp.add(s)
    balls, events, frames = [], [], []
    next_id = 0
    next_spawn = 0.0
    best = 1
    t_final = None
    final_ball = None
    overflow = 0.0
    fill = []                                        # part de la boîte occupée, à chaque demi-seconde
    dt = 1 / STEP

    def make(level, x, y, v, ang, w, t, r0=None):
        nonlocal next_id
        r = radius(level)
        m = r * r / 1000
        bd = pymunk.Body(m, pymunk.moment_for_circle(m, 0, r))
        bd.position, bd.velocity, bd.angle, bd.angular_velocity = (x, y), v, ang, w
        sh = pymunk.Circle(bd, r0 or r)
        sh.friction, sh.elasticity = 0.35, 0.25
        sp.add(bd, sh)
        b = Ball()
        b.id, b.level, b.body, b.shape = next_id, level, bd, sh
        b.born, b.r0, b.merged = t, r0 or r, r0 is not None
        next_id += 1
        balls.append(b)
        return b

    def kill(b):
        sp.remove(b.body, b.shape)
        balls.remove(b)

    step = 0
    while True:
        t = step * dt
        if t_final is None and t > max_time:
            break
        if t_final is not None and t > t_final + end[1]:
            break
        # --- chute continue, de plus en plus dense
        if t_final is None and t >= next_spawn:
            top = min(goal - 5, max(2, best - 3))
            lv = rng.choices(range(1, top + 1), [0.62 ** k for k in range(top)])[0]
            alone = [l for l in range(1, top + 1) if sum(b.level == l for b in balls) % 2]
            if alone and rng.random() < 0.45:         # aide un peu les balles restées seules
                lv = rng.choice(alone)
            r = radius(lv)
            cx = (BOX_L + BOX_R) / 2 + 300 * math.sin(t * 1.9) + rng.uniform(-130, 130)
            cx = min(max(cx, BOX_L + r + 4), BOX_R - r - 4)
            y0 = 720 if t == 0 else SPAWN_Y           # la première image montre déjà une balle
            make(lv, cx, y0, (rng.uniform(-60, 60), 500), rng.uniform(-0.4, 0.4), rng.uniform(-2, 2), t)
            rate = 11.0 if t < 2.5 else 5.0 + 2.8 * min(1, t / 50)
            next_spawn = t + rng.uniform(0.75, 1.25) / rate
        # --- gonflement après fusion
        for b in balls:
            if b.merged:
                k = min(1, (t - b.born) / GROW)
                b.shape.unsafe_set_radius(b.r0 + (radius(b.level) - b.r0) * k)
                if k >= 1:
                    b.merged = False
        # --- les balles identiques proches s'attirent
        if t_final is None and step % 4 == 0:
            groups = {}
            for b in balls:
                if b.body.position.y > BOX_T - 100:
                    groups.setdefault(b.level, []).append(b)
            for g in groups.values():
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        d = g[j].body.position - g[i].body.position
                        gap = d.length - 2 * g[i].shape.radius
                        reach = 170 + 1.2 * g[i].shape.radius
                        if gap < reach:
                            dv = d.normalized() * MAGNET * (1 - 0.6 * max(0, gap) / reach) * 4 * dt
                            g[i].body.velocity += dv
                            g[j].body.velocity -= dv
        sp.step(dt)
        # --- fusions
        if t_final is None:
            by = {}
            for b in balls:
                if t - b.born > COOLDOWN and b.body.position.y > BOX_T - 150:
                    by.setdefault(b.level, []).append(b)
            pair = None
            for lv in sorted(by):
                g = by[lv]
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        d = g[i].body.position - g[j].body.position
                        if d.length < g[i].shape.radius + g[j].shape.radius + 1.0:
                            pair = (g[i], g[j])
                            break
                    if pair:
                        break
                if pair:
                    break
            if pair:
                a, b = pair
                p = (a.body.position + b.body.position) / 2
                v = (a.body.velocity + b.body.velocity) / 2
                lv = a.level + 1
                ang = a.body.angle if abs(math.sin(a.body.angle / 2)) < abs(math.sin(b.body.angle / 2)) else b.body.angle
                w = (a.body.angular_velocity + b.body.angular_velocity) / 2
                r0 = a.shape.radius
                kill(a)
                kill(b)
                nb = make(lv, p.x, p.y, (v.x, v.y - 120), ang, w, t, r0)
                events.append((t, "merge", lv, p.x, p.y, lv > best))
                best = max(best, lv)
                # petite poussée sur les voisines
                reach = radius(lv) * 2.4
                for o in balls:
                    if o is nb:
                        continue
                    d = o.body.position - p
                    if 1 < d.length < reach + o.shape.radius:
                        o.body.velocity += d.normalized() * (60 + 22 * lv)
                if lv == goal:
                    t_final, final_ball = t, nb
        else:
            # l'onde de choc finale fait éclater toutes les autres balles
            wave_r = (t - t_final - 0.12) * 1000
            for o in [o for o in balls if o is not final_ball]:
                d = (o.body.position - final_ball.body.position).length
                if d < wave_r:
                    events.append((t, "pop", o.level, o.body.position.x, o.body.position.y, False))
                    kill(o)
            if final_ball in balls:                   # elle se redresse et roule vers le centre
                bd = final_ball.body
                bd.angular_velocity = -5 * math.remainder(bd.angle, 2 * math.pi)
                bd.velocity = (3 * ((BOX_L + BOX_R) / 2 - bd.position.x), bd.velocity.y)
            if final_ball in balls and t > t_final + end[0]:
                q = final_ball.body.position
                events.append((t, "burst", goal, q.x, q.y, False))
                kill(final_ball)
        # --- débordement : une balle posée au-dessus du bord
        if step % 120 == 0:
            fill.append(sum(math.pi * radius(b.level) ** 2 for b in balls) / ((BOX_R - BOX_L) * (BOX_B - BOX_T)))
        if step % 60 == 0:
            for b in balls:
                if b.body.position.y - b.shape.radius < BOX_T and abs(b.body.velocity.y) < 60 and t - b.born > 1:
                    overflow += 1
            if overflow > 150 and not record:         # boîte bouchée : partie abandonnée
                break
        if record and step % (STEP // REC) == 0:
            frames.append({b.id: (b.level, b.body.position.x, b.body.position.y, b.body.angle,
                                  b.shape.radius, b.born if b.r0 < radius(b.level) else -9.0) for b in balls})
        step += 1
    return dict(events=events, t_final=t_final, frames=frames, overflow=overflow, end=end, fill=fill)


def _try(args):
    seed, goal, tmax = args
    s = simulate(seed, goal, tmax)
    rec = [e[0] for e in s["events"] if e[1] == "merge" and e[5]]
    ts = [e[0] for e in s["events"] if e[1] == "merge"]
    quiet = max(np.diff(ts)) if len(ts) > 2 else 99
    return seed, s["t_final"], rec, quiet, s["overflow"]


def find_seed(goal, tmin, tmax, start, tries):
    extra = END_HOLD + (SLOW_BEFORE + SLOW_AFTER) * (1 / SLOW - 1)
    best = None
    with Pool() as pool:
        for seed, tf, rec, quiet, over in pool.imap(_try, [(s, goal, tmax) for s in range(start, start + tries)]):
            if tf is None or not tmin <= tf + extra <= tmax:
                continue
            # bon rythme : pas de blanc, pas de débordement, pas de longue attente entre deux records
            score = max(np.diff(rec)) + 6 * quiet + 0.4 * over
            if best is None or score < best[0]:
                best = (score, seed, tf + extra)
    if best is None:
        sys.exit("Aucune partie trouvée : élargis --min/--max ou change --start.")
    return best[1]


def pick_hook(sim, goal, tmin, tmax):
    """Meilleure grosse fusion pour ouvrir la version courte : (score, instant de départ)."""
    tf = sim["t_final"]
    extra = SHORT_END[1] + (SLOW_BEFORE + SLOW_AFTER) * (1 / SLOW - 1)
    merges = [e for e in sim["events"] if e[1] == "merge"]
    best = None
    for t, _, lv, _x, _y, rec in merges:
        t0 = t - HOOK
        if lv < goal - 3 or t0 < 0 or not tmin <= tf + extra - t0 <= tmax:
            continue
        big = [e[0] for e in merges if e[0] >= t and e[2] >= goal - 4]
        early = sum(e[2] for e in merges if t < e[0] < t + 3)          # action juste après l'accroche
        wait = max(np.diff(big))                                       # plus long creux sans grosse fusion
        fill = sim["fill"][int(t0 * 2)]
        score = 40 * fill + 5 * (lv - goal + 3) + 3 * rec + 0.15 * early - 1.2 * wait - 0.1 * sim["overflow"]
        if best is None or score > best[0]:
            best = (score, t0)
    return best


def _try_short(args):
    seed, goal, tmin, tmax = args
    sim = simulate(seed, goal, 110, end=SHORT_END)
    return seed, pick_hook(sim, goal, tmin, tmax) if sim["t_final"] else None


def find_short(goal, tmin, tmax, start, tries):
    with Pool() as pool:
        res = [(h[0], seed) for seed, h in
               pool.imap(_try_short, [(s, goal, tmin, tmax) for s in range(start, start + tries)]) if h]
    if not res:
        sys.exit("Aucune partie trouvée : élargis --min/--max ou change --start.")
    return max(res)[1]


# ---------------------------------------------------------------- ralenti final
class Clock:
    """Passe du temps de la vidéo au temps simulé, et inversement."""

    def __init__(self, tf, start=0.0):
        self.start = start                           # la vidéo commence à cet instant simulé
        self.a, self.b = tf - SLOW_BEFORE, tf + SLOW_AFTER
        self.len = (self.b - self.a) / SLOW

    def to_sim(self, t):
        t += self.start
        if t < self.a:
            return t
        if t < self.a + self.len:
            return self.a + (t - self.a) * SLOW
        return self.b + t - self.a - self.len

    def to_video(self, s):
        return self._stretch(s) - self.start

    def _stretch(self, s):
        if s < self.a:
            return s
        if s < self.b:
            return self.a + (s - self.a) / SLOW
        return self.a + self.len + s - self.b


# ---------------------------------------------------------------- audio
SR = 44100
# La mineur pentatonique qui descend, de la balle 4 jusqu'à la balle finale
SCALE = [880.0, 659.26, 523.25, 440.0, 329.63, 220.0, 164.81, 110.0, 82.41, 55.0]


def merge_sound(k, n):
    """k = rang de la fusion (0 = la plus petite), n = nombre de rangs."""
    x = k / (n - 1)
    f = SCALE[round(x * (len(SCALE) - 1))]
    dur = 0.55 + 2.6 * x ** 1.6
    t = np.arange(int(SR * dur)) / SR
    bend = 0.10 + 0.9 * x ** 2                       # attaque qui plonge vers le grave
    ph = 2 * np.pi * np.cumsum(f * (1 + bend * np.exp(-t * 28))) / SR
    dec = 9.0 - 7.2 * x
    s = np.sin(ph) * np.exp(-t * dec)
    s += 0.30 * np.sin(2 * ph) * np.exp(-t * dec * 1.5)
    s += 0.16 * (1 - x) * np.sin(3.93 * ph) * np.exp(-t * 26)      # bois de marimba
    if x > 0.45:
        # harmoniques en plus : un haut-parleur de téléphone ne sort pas les basses pures
        g = (x - 0.45) / 0.55
        s = s * (1 - 0.35 * g) + 0.55 * g * np.tanh(3.5 * s)
        for h, a in ((3, 0.30), (4, 0.22), (5, 0.14), (6, 0.08)):
            s += g * a * np.sin(h * ph) * np.exp(-t * (dec + 1.2 * h))
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.03)
    return s * (0.16 + 0.62 * x ** 1.5)


def noise_hit(rng, dur, smooth, decay):
    n = int(SR * dur)
    s = np.convolve(rng.standard_normal(n), np.ones(smooth) / smooth ** 0.5, mode="same")
    return s * np.exp(-np.arange(n) / SR * decay)


def add(buf, sig, t, pan=0.0):
    i = max(0, int(t * SR))
    j = min(len(buf), i + len(sig))
    if j > i:
        buf[i:j, 0] += sig[: j - i] * (1 - 0.45 * max(0, pan))
        buf[i:j, 1] += sig[: j - i] * (1 + 0.45 * min(0, pan))


def build_audio(events, clock, goal, total, path):
    buf = np.zeros((int(SR * (total + 4)), 2))
    rng = np.random.default_rng(1)
    n = goal - 1
    bank = [merge_sound(k, n) for k in range(n)]
    pops = 0
    for t, kind, lv, x, _, rec in events:
        tv = clock.to_video(t)
        if tv < 0:
            continue
        pan = (x - W / 2) / (W / 2)
        if kind == "merge":
            k = lv - 2
            add(buf, bank[k], tv, pan * (1 - k / n))
            if rec and k >= 4:
                add(buf, noise_hit(rng, 0.8, 40, 7) * 0.05 * k / n, tv)
            if lv == goal:
                add(buf, noise_hit(rng, 2.5, 60, 2.2) * 0.16, tv)
                # montée inversée pendant le ralenti
                d = clock.len * 0.85
                tt = np.arange(int(SR * d)) / SR
                rise = np.sin(2 * np.pi * np.cumsum(60 + 160 * (tt / d) ** 2) / SR) * (tt / d) ** 2
                rise += np.convolve(rng.standard_normal(len(tt)), np.ones(12) / 12, mode="same") * (tt / d) ** 3
                add(buf, rise * 0.22, tv - d)
        elif kind == "pop":
            f = 700 - 14 * min(pops, 30)
            tt = np.arange(int(SR * 0.12)) / SR
            add(buf, np.sin(2 * np.pi * f * (1 + 6 * tt) * tt) * np.exp(-tt * 45) * 0.16, tv, pan)
            pops += 1
        else:
            add(buf, noise_hit(rng, 0.7, 8, 9) * 0.10, tv)
            add(buf, bank[-2] * 0.8, tv)
    # petite réverbération
    m = int(SR * 1.1)
    ir = np.random.default_rng(7).standard_normal((m, 2)) * np.exp(-np.arange(m) / SR * 5.5)[:, None] * 0.022
    ir[0] = 1.0
    nfft = 1 << (len(buf) + m).bit_length()
    wet = np.fft.irfft(np.fft.rfft(buf, nfft, axis=0) * np.fft.rfft(ir, nfft, axis=0), nfft, axis=0)
    wet = wet[: int(SR * total)]
    gain = min(1.25, 0.21 / np.sqrt(np.mean(wet ** 2)))      # évite la saturation quand tout fusionne en même temps
    wet = np.tanh(wet * gain) * 0.9
    fade = int(SR * 0.12)
    wet[-fade:] *= np.linspace(1, 0, fade)[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((wet * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- rendu
def load_font(size):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return pygame.font.Font(f, size)
    return pygame.font.Font(None, int(size * 1.3))


def text_surface(font, txt, color=(255, 255, 255), outline=6, shade=(0, 0, 0)):
    base = font.render(txt, True, color)
    surf = pygame.Surface((base.get_width() + outline * 2, base.get_height() + outline * 2), pygame.SRCALPHA)
    shadow = font.render(txt, True, shade)
    for dx in range(-outline, outline + 1, 2):
        for dy in range(-outline, outline + 1, 2):
            if dx * dx + dy * dy <= outline * outline:
                surf.blit(shadow, (dx + outline, dy + outline))
    surf.blit(base, (outline, outline))
    return surf


def ball_body(level, r, rainbow=False):
    """Bille néon : cœur sombre teinté, bord lumineux (sans le chiffre)."""
    n = int(2 * r + 6)
    yy, xx = np.mgrid[0:n, 0:n] - (n - 1) / 2
    col = np.broadcast_to(np.array(COLORS[level], float), (n, n, 3))
    if rainbow:                                      # la balle finale porte toutes les couleurs
        ph = np.arctan2(yy, xx)[..., None] + np.array([0, -2.1, 2.1])
        col = 150 + 105 * np.cos(ph)
    d = np.hypot(xx, yy)
    q = np.clip(d / r, 0, 1)
    fill = 0.36 + 0.40 * q ** 2.5
    edge = max(3.0, r * 0.075)
    rim = np.clip((d - (r - edge)) / 1.5, 0, 1)
    rgb = col * ((fill + 0.2 * rainbow) * (1 - rim) + rim)[..., None] + 90 * rim[..., None]
    hi = np.exp(-(((xx + r * 0.30) / (r * 0.42)) ** 2 + ((yy + r * 0.52) / (r * 0.22)) ** 2))
    rgb += 105 * (hi * (1 - rim))[..., None]
    s = pygame.Surface((n, n), pygame.SRCALPHA)
    pygame.surfarray.blit_array(s, np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
    pygame.surfarray.pixels_alpha(s)[:] = (np.clip(r + 0.5 - d, 0, 1) * 255).astype(np.uint8).T
    return s


def ball_number(level, r):
    txt = str(2 ** level)
    size = int(r * {1: 1.15, 2: 1.0, 3: 0.80, 4: 0.66}.get(len(txt), 0.5))
    dark = tuple(int(c * 0.16) for c in COLORS[level])
    return text_surface(load_font(size), txt, (255, 255, 255), max(2, int(r * 0.06)), dark)


G = {}
GS = 4


def init_render(sim, goal, title, start=0.0):
    pygame.font.init()
    bg = pygame.Surface((W, H))
    for y in range(H):
        k = y / H
        bg.fill(tuple(int(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOT)), (0, y, W, 1))
    y = 165
    title_layer = pygame.Surface((W, H), pygame.SRCALPHA)
    for ln in title.split("|"):
        size = 80
        s = text_surface(load_font(size), ln)
        while s.get_width() > W - 90:
            size -= 2
            s = text_surface(load_font(size), ln)
        title_layer.blit(s, (W // 2 - s.get_width() // 2, y))
        y += s.get_height() - 10
    merges = [e for e in sim["events"] if e[1] == "merge"]
    G.update(sim=sim, goal=goal, bg=bg, title=title_layer, clock=Clock(sim["t_final"], start),
             body={l: ball_body(l, radius(l), l == goal) for l in range(1, goal + 1)},
             num={l: ball_number(l, radius(l)) for l in range(1, goal + 1)},
             chip={l: (ball_body(l, 34, l == goal), ball_number(l, 34)) for l in range(1, goal + 1)},
             ev_t=[e[0] for e in sim["events"]],
             reached={l: min((e[0] for e in merges if e[2] >= l), default=1e9) if l > 1 else 0.0
                      for l in range(1, goal + 1)})


def particles(ev, idx, t, screen, glow, ox, oy):
    """Éclats calculés directement depuis l'âge : chaque image est indépendante."""
    t0, kind, lv, x, y, _ = ev
    age = t - t0
    rng = random.Random(idx * 7919)
    col = COLORS[lv]
    r = radius(lv)
    if kind == "merge":
        n, vmax, life = 5 + lv * 3, 260 + 75 * lv, 0.35 + 0.05 * lv
        if lv == G["goal"]:
            n, vmax, life = 220, 1900, 1.8
    elif kind == "pop":
        n, vmax, life = 10 + lv * 2, 420, 0.5
    else:
        n, vmax, life = 260, 1300, 0.65
    if age < life:
        for _ in range(n):
            a, sp = rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 1) * vmax
            lf, size = life * rng.uniform(0.5, 1), rng.uniform(2.5, 4.5 + lv * 0.45)
            c0 = COLORS[rng.randint(1, G["goal"] - 1)] if lv == G["goal"] else col
            if age >= lf:
                continue
            k = 1 - age / lf
            s = (1 - math.exp(-3 * age)) / 3
            r0 = r * (rng.random() ** 0.5 if kind == "burst" else 0.85)
            px = x + ox + math.cos(a) * (r0 + sp * s)
            py = y + oy + math.sin(a) * (r0 + sp * s) + 700 * age * age
            c = tuple(int(v * k) for v in c0)
            pygame.draw.circle(screen, c, (px, py), max(1, size * (0.4 + 0.6 * k)))
            pygame.draw.circle(glow, c, (px / GS, py / GS), max(1, size / GS))
    # onde de choc
    if kind == "merge" and lv >= 4:
        dur = 0.28 + 0.03 * lv if lv < G["goal"] else 1.1
        if age < dur:
            k = 1 - age / dur
            rr = r + (r * 1.6 if lv < G["goal"] else 1500) * (1 - k * k)
            c = tuple(int(v * k * (0.35 + 0.06 * lv)) for v in map(lambda v: min(v, 255), col))
            pygame.draw.circle(screen, tuple(min(255, v) for v in c), (x + ox, y + oy), rr, max(1, int((2 + lv) * k)))
            pygame.draw.circle(glow, tuple(min(255, v) for v in c), ((x + ox) / GS, (y + oy) / GS), rr / GS, 3)


def draw_frame(i):
    sim, goal, clock = G["sim"], G["goal"], G["clock"]
    t = clock.to_sim(i / FPS)
    tf = sim["t_final"]
    evs, ev_t = sim["events"], G["ev_t"]
    lo, hi = bisect_right(ev_t, t - 2.0), bisect_right(ev_t, t)
    recent = [(k, evs[k]) for k in range(lo, hi)]

    # --- secousses et lumière dépendent des grosses fusions récentes
    shake = flash = 0.0
    for _, (t0, kind, lv, *_r) in recent:
        if kind == "merge" and lv >= 6:
            f = (lv - 5) / (goal - 5)
            shake += 20 * f ** 1.6 * math.exp(-(t - t0) * 9)
            flash += 0.32 * f ** 3 * math.exp(-(t - t0) * 6)
        elif kind == "burst":
            shake += 10 * math.exp(-(t - t0) * 9)
    rng = random.Random(i)
    ox, oy = rng.uniform(-shake, shake), rng.uniform(-shake, shake)

    screen = G["bg"].copy()
    glow = pygame.Surface((W // GS, H // GS))

    # --- boîte
    best = max(l for l, tt in G["reached"].items() if tt <= t)
    bc = COLORS[best] if t < tf + sim["end"][0] else COLORS[1]
    pts = [(BOX_L - WALL / 2 + ox, BOX_T + oy), (BOX_L - WALL / 2 + ox, BOX_B + WALL / 2 + oy),
           (BOX_R + WALL / 2 + ox, BOX_B + WALL / 2 + oy), (BOX_R + WALL / 2 + ox, BOX_T + oy)]
    for a, b in zip(pts, pts[1:]):
        pygame.draw.line(screen, bc, a, b, WALL)
        pygame.draw.line(glow, tuple(int(c * 0.6) for c in bc), (a[0] / GS, a[1] / GS), (b[0] / GS, b[1] / GS), 4)
    for p in pts:
        pygame.draw.circle(screen, bc, p, WALL / 2)

    # --- balles, interpolées entre deux images enregistrées
    fr = sim["frames"]
    f = min(t * REC, len(fr) - 1.001)
    a, b, k = fr[int(f)], fr[int(f) + 1], f - int(f)
    for bid, (lv, x, y, ang, r, born) in a.items():
        if bid in b:
            _, x2, y2, ang2, r2, _ = b[bid]
            x, y, ang, r = x + (x2 - x) * k, y + (y2 - y) * k, ang + (ang2 - ang) * k, r + (r2 - r) * k
        age = t - born
        pop = 0.13 * math.exp(-age * 11) * math.cos(age * 26) if age < 0.6 and born >= 0 else 0
        if lv == goal:
            pop += 0.018 * math.sin((t - tf) * 7)
        sc = r / radius(lv) * (1 + pop)
        if y < SPAWN_Y + 90:
            sc *= min(1, max(0.05, (y - SPAWN_Y + 10) / 80))
        body = G["body"][lv]
        if abs(sc - 1) > 0.003:
            body = pygame.transform.smoothscale_by(body, sc)
        px, py = x + ox, y + oy
        screen.blit(body, (round(px - body.get_width() / 2), round(py - body.get_height() / 2)))
        num = pygame.transform.rotozoom(G["num"][lv], -math.degrees(ang), sc)
        screen.blit(num, (round(px - num.get_width() / 2), round(py - num.get_height() / 2)))
        hot = 1 + (0.4 if lv == goal else 1.6) * math.exp(-age * 7) if born >= 0 else 1
        gc = tuple(min(255, int(c * 0.34 * hot)) for c in COLORS[lv])
        pygame.draw.circle(glow, gc, (px / GS, py / GS), radius(lv) * sc / GS + 2, 5 if hot < 1.2 else 0)

    for idx, ev in recent:
        particles(ev, idx, t, screen, glow, ox, oy)

    # --- échelle des paliers atteints
    n = goal
    for lv in range(1, n + 1):
        cx = W / 2 + (lv - (n + 1) / 2) * min(86, 940 / n)
        cy = 455
        t0 = G["reached"].get(lv, 1e9)
        on = t0 <= t < tf + sim["end"][0] or lv == 1
        if on:
            age = t - t0
            sc = 1 + 0.55 * math.exp(-age * 5) if lv > 1 else 1
            for s in G["chip"][lv]:
                s = pygame.transform.smoothscale_by(s, sc) if sc > 1.01 else s
                screen.blit(s, (cx - s.get_width() / 2, cy - s.get_height() / 2))
            pygame.draw.circle(glow, tuple(int(c * 0.5) for c in COLORS[lv]), (cx / GS, cy / GS), 34 * sc / GS)
        else:
            pygame.draw.circle(screen, tuple(int(c * 0.35) for c in COLORS[lv]), (cx, cy), 34, 3)
            s = G["chip"][lv][1].copy()
            s.set_alpha(90)
            screen.blit(s, (cx - s.get_width() / 2, cy - s.get_height() / 2))

    g = pygame.transform.smoothscale(pygame.transform.gaussian_blur(glow, 6), (W, H))
    screen.blit(g, (0, 0), special_flags=pygame.BLEND_ADD)
    if flash > 0.01:
        screen.fill((min(255, int(150 * flash)),) * 3, special_flags=pygame.BLEND_ADD)
    screen.blit(G["title"], (0, 0))
    return pygame.image.tobytes(screen, "RGB")


def render(seed, goal, title, out, max_time, preview=False, still=None, short=None):
    sim = simulate(seed, goal, max_time, record=True, end=SHORT_END if short else (END_BALL, END_HOLD))
    if sim["t_final"] is None:
        sys.exit("Cette partie n'atteint pas l'objectif, essaie une autre graine.")
    start = 0.0
    if short:
        hook = pick_hook(sim, goal, *short)
        if hook is None:
            sys.exit("Pas de bonne accroche dans cette partie, essaie une autre graine.")
        start = hook[1]
    clock = Clock(sim["t_final"], start)
    total = clock.to_video(sim["t_final"] + sim["end"][1])
    n_frames = int(total * FPS)
    print(f"Graine {seed} : {total:.1f} s, {sum(e[1] == 'merge' for e in sim['events'])} fusions")
    if still:
        init_render(sim, goal, title, start)
        for s in still:
            t = s if s >= 0 else clock.to_video(sim["t_final"]) - s - 100
            img = pygame.image.frombytes(draw_frame(int(t * FPS)), (W, H), "RGB")
            pygame.image.save(img, f"{os.path.splitext(out)[0]}_{s:g}.png")
        return
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        build_audio(sim["events"], clock, goal, total, wav)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
             "-c:v", "libx264", "-preset", "veryfast" if preview else "medium", "-crf", "24" if preview else "18",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
            stdin=subprocess.PIPE)
        with Pool(initializer=init_render, initargs=(sim, goal, title, start)) as pool:
            for i, data in enumerate(pool.imap(draw_frame, range(n_frames), chunksize=4)):
                ff.stdin.write(data)
                if i % 600 == 0:
                    print(f"  image {i}/{n_frames}", flush=True)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg a échoué.")
    print("Vidéo écrite :", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", type=int, default=2048, choices=[256, 512, 1024, 2048], help="balle finale")
    ap.add_argument("--seed", type=int, default=None, help="graine fixe (sinon recherche automatique)")
    ap.add_argument("--start", type=int, default=0, help="première graine testée")
    ap.add_argument("--tries", type=int, default=160, help="nombre de parties simulées")
    ap.add_argument("--short", action="store_true", help="version courte : démarre boîte pleine, sur une grosse fusion")
    ap.add_argument("--min", type=float, default=None, help="durée minimale (s), 62 par défaut, 36 avec --short")
    ap.add_argument("--max", type=float, default=None, help="durée maximale (s), 85 par défaut, 42 avec --short")
    ap.add_argument("--title", default=None, help="titre, '|' pour un retour à la ligne")
    ap.add_argument("--out", default="merge_drop.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide")
    ap.add_argument("--still", type=float, nargs="*", help="exporte seulement des images à ces instants (s)")
    a = ap.parse_args()
    goal = int(math.log2(a.goal))
    a.min = a.min or (36 if a.short else 62)
    a.max = a.max or (42 if a.short else 85)
    if a.seed is None:
        a.seed = (find_short if a.short else find_seed)(goal, a.min, a.max, a.start, a.tries)
    render(a.seed, goal, a.title or f"Every merge gets deeper|Can it reach {a.goal}?", a.out,
           300, a.preview, a.still, (a.min, a.max) if a.short else None)


if __name__ == "__main__":
    main()
