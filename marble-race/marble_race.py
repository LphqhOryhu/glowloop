#!/usr/bin/env python3
"""
Marble Race : génère une course de billes à élimination en vidéo verticale (1080x1920).

    1. "Pick your marble" : les 8 billes sont présentées une par une
    2. transition : elles tombent dans la grille de départ, 3-2-1-GO
    3. la course : à chaque porte, la dernière bille est éliminée
    4. les 3 survivantes se disputent l'arrivée

Le script simule beaucoup de courses (vraie physique, même règles pour toutes les
billes) et garde la plus serrée, puis rend la vidéo. Sons 100 % synthétisés.
Musique : "Dans l'antre du roi de la montagne" (Grieg, domaine public), qui accélère.

Dépendances : pip install pymunk pygame-ce numpy   +  ffmpeg dans le PATH

Exemples :
    python marble_race.py                            # cherche une course puis rend la vidéo
    python marble_race.py --start 1000 --out v2.mp4  # une autre course
    python marble_race.py --seed 42                  # refait exactement cette course
    python marble_race.py --exclude HONEY --hue 0.3 --title "Choose your marble"
    python marble_race.py --theme countries          # drapeaux de 8 pays
    python marble_race.py --short --theme countries  # version de 25 à 35 s, sans présentation
    python marble_race.py --order holes,pegs,ramps,spinners,bumpers   # autre parcours
"""
import argparse
import colorsys
import math
import os
import random
import subprocess
import sys
import tempfile
import wave
from bisect import bisect_left, bisect_right
from multiprocessing import Pool

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import pymunk

# ---------------------------------------------------------------- réglages
W, H = 1080, 1920
FPS = 60
STEP, REC = 240, 120                # pas physiques / positions enregistrées par seconde
XL, XR = 40, 1040                   # murs du parcours
GRAVITY = 780.0
VMAX = 1150.0
GATE_W = 230                        # ouverture des portes
HOLE_DX = 255                       # les deux trous d'un étage sont à +/- cette distance
START = 1.6                         # la première porte s'ouvre (temps simulé)
LINEUP, DROP = 3.7, 0.95            # présentation, puis chute vers le départ
PRE = LINEUP + DROP
SLOW_BEFORE, SLOW_AFTER, SLOW = 0.40, 0.08, 0.30     # ralenti à l'arrivée
WIN_DELAY, END_HOLD = 0.55, 4.0
HUE = 0.0                           # décalage des couleurs du parcours (--hue)
ORDER = "pegs,ramps,bumpers,spinners,holes"

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
RED = (255, 45, 70)

# Thèmes : (nom, couleur principale, couleur secondaire, motif) pour chaque bille
THEMES = {
    "classic": dict(
        radius=33.0, title="Pick your marble", ask="Which one is yours?", end="Follow for the next race", labels=False, question="Which marble wins?",
        marbles=[
            ("LAVA",   (255, 62, 40),   (255, 190, 50),  "swirl"),
            ("HONEY",  (255, 196, 30),  (120, 66, 0),    "stripes"),
            ("TOXIC",  (70, 235, 70),   (10, 70, 25),    "spots"),
            ("ICE",    (90, 225, 255),  (255, 255, 255), "star"),
            ("OCEAN",  (40, 100, 255),  (150, 210, 255), "stripes"),
            ("GALAXY", (150, 60, 255),  (255, 150, 250), "swirl"),
            ("CANDY",  (255, 90, 190),  (255, 255, 255), "swirl"),
            ("GHOST",  (240, 240, 250), (70, 70, 95),    "star"),
        ]),
    "countries": dict(
        radius=39.0, title="Pick your country", ask="Where are you from?", end="Which country next? Comment it!", labels=True,
        question="Which country wins?",
        marbles=[
            ("USA",     (75, 115, 255),  (255, 255, 255), "flag"),
            ("BRAZIL",  (30, 215, 85),   (255, 223, 0),   "flag"),
            ("UK",      (235, 45, 75),   (255, 255, 255), "flag"),
            ("INDIA",   (255, 150, 50),  (255, 255, 255), "flag"),
            ("MEXICO",  (0, 190, 130),   (255, 255, 255), "flag"),
            ("GERMANY", (255, 206, 30),  (221, 0, 0),     "flag"),
            ("FRANCE",  (130, 175, 255), (255, 255, 255), "flag"),
            ("JAPAN",   (255, 140, 160), (255, 255, 255), "flag"),
        ]),
    "zodiac": dict(
        radius=33.0, title="Pick your sign", ask="What's your sign?", end="Tag someone with this sign", labels=True,
        question="Which sign wins?",
        marbles=[(name, tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h, sat, 1.0)), (255, 255, 255), "glyph" + chr(0x2648 + k))
                 for k, (name, h, sat) in enumerate([
                     ("ARIES", 0.00, 0.80), ("TAURUS", 0.36, 0.80), ("GEMINI", 0.15, 0.80), ("CANCER", 0.55, 0.30),
                     ("LEO", 0.09, 0.85), ("VIRGO", 0.24, 0.65), ("LIBRA", 0.93, 0.45), ("SCORPIO", 0.95, 0.85),
                     ("SAGITTARIUS", 0.76, 0.70), ("CAPRICORN", 0.45, 0.55), ("AQUARIUS", 0.53, 0.85), ("PISCES", 0.63, 0.75)])]),
}


def set_theme(name):
    """Les processus de calcul relisent le thème dans l'environnement."""
    global THEME_SET, MARBLES, N, R, COLS, LINEUP_STEP
    os.environ["MARBLE_THEME"] = name
    THEME_SET = THEMES[name]
    MARBLES, R = THEME_SET["marbles"], THEME_SET["radius"]
    N = len(MARBLES)
    COLS, LINEUP_STEP = (2, 0.30) if N <= 8 else (3, 0.20)


def set_short(on, calm=False):
    """Version courte (25 à 35 s) : pas de présentation, la course est déjà lancée à la première image."""
    global SHORT, CALM, START, LINEUP, DROP, PRE, GRAVITY, VMAX, REOPEN, WIN_DELAY, END_HOLD, R, SLOW_BEFORE
    os.environ["MARBLE_SHORT"] = "calm" if on and calm else "1" if on else ""
    SHORT, CALM, REOPEN = bool(on), bool(on and calm), 0.75
    if on:
        START, LINEUP, DROP, PRE = 0.0, -9.0, 0.5, -0.15
        GRAVITY, VMAX, REOPEN = 950.0, 1300.0, 0.45
        WIN_DELAY, END_HOLD, SLOW_BEFORE = 0.30, 2.2, 0.30
        R = 42.0 if N <= 8 else 37.0
        if calm:                             # même ouverture, billes plus lentes, 4 portes au lieu de 3
            GRAVITY, VMAX, REOPEN, END_HOLD = 600.0, 900.0, 0.70, 2.8


set_theme(os.environ.get("MARBLE_THEME", "classic"))
set_short(os.environ.get("MARBLE_SHORT", ""), os.environ.get("MARBLE_SHORT") == "calm")

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


SYMBOL_FONTS = [                                       # pour les signes du zodiaque
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",
]


def mix(a, b, k):
    return tuple(int(x + (y - x) * k) for x, y in zip(a, b))


def dim(c, k):
    return tuple(int(min(255, max(0, x * k))) for x in c)


def ease(k):
    k = min(1.0, max(0.0, k))
    return k * k * (3 - 2 * k)


# ---------------------------------------------------------------- parcours
class Course:
    """Géométrie pure : sert à la physique et au dessin."""

    def __init__(self, order, seed):
        self.segs = []      # (ax, ay, bx, by, demi-épaisseur, section)
        self.pegs = []      # (x, y, r, section)
        self.bumpers = []   # (x, y, r, section)
        self.spinners = []  # (x, y, demi-longueur, vitesse, phase, section)
        self.holes = []     # (y, largeur, centre, amplitude, vitesse, phase, section)
        self.gates = [0.0]
        self.lines = []
        self.tops = [0.0]
        rg = self.rg = random.Random(seed * 31 + 5)
        if not SHORT:
            self.funnel(-250, 0, 0)
        y = 0.0
        for i, name in enumerate(order + ["final"]):
            self.sec = i + 1
            self.flip = rg.random() < 0.5
            y = getattr(self, "_" + name)(y + 150)      # renvoie la hauteur de la ligne
            self.lines.append(y)
            if name != "final":
                self.funnel(y + 110, y + 350, self.sec)
                y += 350
                self.gates.append(y)
                self.tops.append(y)
        self.finish = self.lines[-1]
        self.floor = self.finish + 520
        self.bottom = self.finish + 1100
        self.colors = [self.hue(k) for k in range(len(order) + 2)]

    @staticmethod
    def hue(k):
        h = [0.52, 0.52, 0.78, 0.40, 0.60, 0.90, 0.13][k % 7]
        return tuple(int(c * 255) for c in colorsys.hsv_to_rgb((h + HUE) % 1, 0.62, 1.0))

    def mx(self, x):
        return W - x if self.flip else x

    def seg(self, ax, ay, bx, by, r=9):
        self.segs.append((self.mx(ax), ay, self.mx(bx), by, r, self.sec))

    def funnel(self, y0, y1, sec, w=GATE_W):
        for s in (-1, 1):
            wall = XL if s < 0 else XR
            self.segs.append((wall, y0, W / 2 + s * (w / 2 + 9), y1, 9, sec))

    def _pegs(self, y):
        rows = 5 if SHORT else 9
        for row in range(rows):
            odd = row % 2
            for k in range(7 - odd):
                self.pegs.append((W / 2 + (k - (6 - odd) / 2) * 152, y + row * 138, 15, self.sec))
        return y + rows * 138 + 10

    def _ramps(self, y):
        rows = 2 if SHORT else 4
        for k in range(rows):
            x0, x1 = (XL, XR - 175) if k % 2 == 0 else (XR, XL + 175)
            self.seg(x0, y + k * 300, x1, y + k * 300 + 215)
        return y + rows * 300 + 40

    def _bumpers(self, y):
        rows = 3 if SHORT else 6
        for row, xs in enumerate([(270, 810), (540,), (215, 865), (540,), (300, 780), (540,)][:rows]):
            for x in xs:
                self.bumpers.append((x, y + 60 + row * 200, 66, self.sec))
            if len(xs) == 1:
                for s in (-1, 1):
                    self.pegs.append((W / 2 + s * 250, y + 60 + row * 200, 18, self.sec))
                    wall = XL if s < 0 else XR
                    self.segs.append((wall, y + row * 200 + 10, wall - s * 110, y + row * 200 + 80, 9, self.sec))
        return y + rows * 200 + 40

    def _spinners(self, y):
        rows = 2 if SHORT else 3
        d = -1 if self.flip else 1
        for row, xs in enumerate([(290, 790), (540,), (290, 790)][:rows]):
            for j, x in enumerate(xs):
                w = d * (2.3 + 0.25 * row) * (1 if (row + j) % 2 else -1)
                self.spinners.append((x, y + 170 + row * 290, 190 if len(xs) == 2 else 205, w, self.rg.uniform(0, 3), self.sec))
            if len(xs) == 1:
                for s in (-1, 1):
                    wall = XL if s < 0 else XR
                    self.segs.append((wall, y + 50 + row * 290, wall - s * 240, y + 175 + row * 290, 9, self.sec))
        return y + rows * 290 + 130

    def _holes(self, y):
        rows = 2 if SHORT else 4
        for row in range(rows):
            self.holes.append((y + 90 + row * 270, 200, W / 2, 200, (1.55 + 0.1 * row) * (1 if row % 2 else -1),
                               self.rg.uniform(0, 6.28), self.sec))
        return y + rows * 270 + 40

    def _final(self, y):
        if SHORT:
            for x, w in ((290, 2.6), (790, -2.6)):
                self.spinners.append((x, y + 170, 190, w, self.rg.uniform(0, 3), self.sec))
            self.seg(XL, y + 420, XR - 190, y + 630)
            self.holes.append((y + 800, 200, W / 2, 200, 1.6, self.rg.uniform(0, 6.28), self.sec))
            y += 950
            for row in range(3):
                for k in range(7 - row % 2):
                    self.pegs.append((W / 2 + (k - (6 - row % 2) / 2) * 152, y + row * 138, 15, self.sec))
            return y + 3 * 138 + 60
        for row in range(4):
            odd = row % 2
            for k in range(7 - odd):
                self.pegs.append((W / 2 + (k - (6 - odd) / 2) * 152, y + row * 138, 15, self.sec))
        y += 4 * 138 + 170
        for x, w in ((290, 2.6), (790, -2.6)):
            self.spinners.append((x, y, 190, w, self.rg.uniform(0, 3), self.sec))
        y += 260
        for k in range(2):
            x0, x1 = (XL, XR - 175) if k % 2 == 0 else (XR, XL + 175)
            self.seg(x0, y + k * 300, x1, y + k * 300 + 215)
        y += 2 * 300 + 20
        self.holes.append((y + 60, 200, W / 2, 200, 1.6, self.rg.uniform(0, 6.28), self.sec))
        y += 130
        for row in range(4):
            odd = row % 2
            for k in range(7 - odd):
                self.pegs.append((W / 2 + (k - (6 - odd) / 2) * 152, y + 80 + row * 138, 15, self.sec))
        return y + 4 * 138 + 130


def plates(h):
    """Les trois plaques d'un étage mobile, séparées par deux trous."""
    g = h[1] / 2 + 10
    return [(-1300, -HOLE_DX - g), (-HOLE_DX + g, HOLE_DX - g), (HOLE_DX + g, 1300)]


def quotas(gates):
    """Nombre de billes éliminées à chaque porte, pour en garder 3 en finale."""
    q, rest = divmod(N - 3, gates)
    return [q + (k < rest) for k in range(gates)]


def hole_x(h, t):
    return h[2] + h[3] * math.sin(h[4] * t + h[5])


# ---------------------------------------------------------------- physique
def simulate(seed, order, record=False, max_time=110):
    rng = random.Random(seed)
    c = Course(order, seed)
    sp = pymunk.Space()
    sp.gravity = (0, GRAVITY)
    sp.iterations = 15
    st = sp.static_body
    events = []
    now = [0.0]
    MARB, FIX, BUMP = 1, 2, 3

    def stat(shape, kind=FIX, idx=0, e=0.55, f=0.25):
        shape.elasticity, shape.friction, shape.collision_type, shape.tag = e, f, kind, idx
        sp.add(shape)

    for x in (XL - 60, XR + 60):
        stat(pymunk.Segment(st, (x, -4000), (x, c.floor + 60), 60))
    stat(pymunk.Segment(st, (0, c.floor + 40), (W, c.floor + 40), 40), e=0.3)
    for ax, ay, bx, by, r, _ in c.segs:
        stat(pymunk.Segment(st, (ax, ay), (bx, by), r), e=0.4, f=0.12)
    for i, (x, y, r, _) in enumerate(c.pegs):
        stat(pymunk.Circle(st, r, (x, y)), idx=("p", i), e=0.75)
    for i, (x, y, r, _) in enumerate(c.bumpers):
        stat(pymunk.Circle(st, r, (x, y)), BUMP, ("b", i), e=0.6)
    kin = []
    for i, (x, y, ln, w, ph, _) in enumerate(c.spinners):
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position, b.angle, b.angular_velocity = (x, y), ph, w
        sp.add(b)
        for a in (0, math.pi / 2):
            v = (math.cos(a) * ln, math.sin(a) * ln)
            stat(pymunk.Segment(b, (-v[0], -v[1]), v, 10), idx=("s", i), e=0.4)
    for h in c.holes:
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position = (hole_x(h, 0), h[0])
        sp.add(b)
        for x0, x1 in plates(h):
            stat(pymunk.Segment(b, (x0, 0), (x1, 0), 10), e=0.35, f=0.0)
        kin.append((b, h))
    gates = []
    for g in c.gates:
        s = pymunk.Segment(st, (W / 2 - GATE_W / 2, g + 9), (W / 2 + GATE_W / 2, g + 9), 10)
        stat(s, e=0.3)
        gates.append(s)

    grid = [(W / 2 + (k % 4 - 1.5) * 200 + rng.uniform(-25, 25), -500 - 120 * ((N - 1) // 4 - 1) + 120 * (k // 4) + rng.uniform(-10, 10)) for k in range(N)]
    if SHORT:                                # étalées sur tout l'écran, déjà lancées
        grid = [(W / 2 + (k % 4 - 1.5) * 235 + rng.uniform(-30, 30), -420 + (270 if N <= 8 else 190) * (k // 4) + 40 * (k % 2)
                 + rng.uniform(-15, 15)) for k in range(N)]
    rng.shuffle(grid)
    body = {}
    for i in range(N):
        m = 1.0
        b = pymunk.Body(m, pymunk.moment_for_circle(m, 0, R))
        b.position, b.velocity = grid[i], (rng.uniform(-90, 90), 700) if not SHORT else (rng.uniform(-260, 260), 300 if CALM else 420)
        s = pymunk.Circle(b, R)
        s.elasticity, s.friction, s.collision_type, s.tag = 0.8, 0.25, MARB, i
        sp.add(b, s)
        body[i] = b

    def hit(arb, space, data):
        if not arb.is_first_contact:
            return
        a, b = arb.shapes
        J = arb.total_impulse.length
        if J < 60:
            return
        if a.collision_type != MARB:
            a, b = b, a
        p = arb.contact_point_set.points
        q = p[0].point_a if p else a.body.position
        events.append((now[0], "hit", a.tag, b.tag, q.x, q.y, min(1.0, J / 700)))

    def bump(arb, space, data):
        a, b = arb.shapes
        if a.collision_type != MARB:
            a, b = b, a
        d = (a.body.position - b.offset).normalized()
        v = a.body.velocity
        vn = v.dot(d)
        if vn < 640:
            a.body.velocity = v + d * (640 - vn)
            events.append((now[0], "hit", a.tag, b.tag, *(b.offset + d * b.radius), 1.0))

    sp.on_collision(MARB, None, post_solve=hit)
    sp.on_collision(MARB, BUMP, post_solve=hit, separate=bump)

    dt = 1 / STEP
    alive = list(range(N))
    passed, closed, quota = [], [], quotas(len(c.gates) - 1) + [0]
    sec = 0                                  # nombre de portes ouvertes
    t_open, t_final, winner = START, None, None
    opened, outs, frames, ranks = [], [], [], []
    slow = {i: 0.0 for i in alive}
    drama = 0.0
    step = 0
    while True:
        t = step * dt
        now[0] = t
        if t > max_time or (t_final is not None and t > t_final + END_HOLD + 1):
            break
        if t_open is not None and t >= t_open:
            sp.remove(gates[sec])
            events.append((t, "gate", sec, c.gates[sec]))
            opened.append(t)
            sec += 1
            t_open, passed = None, []
        for b, h in kin:
            b.velocity = ((hole_x(h, t + dt) - b.position.x) / dt, 0)
        for i in alive:
            b = body[i]
            v = b.velocity.length
            if v > VMAX:
                b.velocity *= VMAX / v
            slow[i] = slow[i] + dt if v < 25 else 0.0
            # bille coincée hors d'une file d'attente : petite pichenette
            if slow[i] > 1.2 and i not in passed and sec and t_final is None and not any(
                    0 < h[0] - b.position.y < 60 for h in c.holes):
                b.velocity += (rng.uniform(-260, 260), -220)
                slow[i] = 0.0
        sp.step(dt)
        if sec and t_open is None and t_final is None:
            line = c.lines[sec - 1]
            for i in alive:
                if i not in passed and body[i].position.y > line:
                    passed.append(i)
                    if sec == len(c.lines):
                        t_final, winner = t, i
                        ys = sorted((body[j].position.y for j in alive), reverse=True)
                        drama += max(0, 1 - (ys[0] - ys[1]) / 500) * 5
                        events.append((t, "win", i, body[i].position.x, line))
                        break
                    events.append((t, "pass", i, body[i].position.x, line, len(passed)))
            if t_final is None and len(passed) == len(alive) - quota[sec - 1]:
                late = sorted((i for i in alive if i not in passed), key=lambda i: body[i].position.y)
                gap = line - body[late[-1]].position.y           # la mieux placée des éliminées
                drama += max(0, 1 - gap / 700) * 2
                for last in late:
                    p = body[last].position
                    outs.append((t, last, line - p.y, passed[-1]))
                    events.append((t, "out", last, p.x, p.y, len(alive)))
                    sp.remove(body[last], *body[last].shapes)
                    alive.remove(last)
                closed.append(t)
                t_open = t + REOPEN
        if step % (STEP // REC) == 0:
            if step % 12 == 0:
                order_now = passed + sorted((i for i in alive if i not in passed), key=lambda i: -body[i].position.y)
                if not sec and ranks:
                    order_now = ranks[-1]
                order_now = order_now + [o[1] for o in reversed(outs)]
            ranks.append(order_now)
            if record:
                frames.append({i: (body[i].position.x, body[i].position.y, body[i].angle) for i in alive})
        step += 1
    if t_final is not None:                  # le gagnant a-t-il frôlé l'élimination ?
        drama += 1.5 * any(o[3] == winner for o in outs)
        drama += 1.0 * (ranks[min(len(ranks) - 1, int((opened[-1] + 2) * REC))][0] != winner)
    return dict(course=c, events=events, t_final=t_final, winner=winner, outs=outs, opened=opened, closed=closed, quota=quota,
                frames=frames, ranks=ranks, drama=drama, start=grid)


class Clock:
    """Temps vidéo <-> temps simulé (présentation avant, ralenti à l'arrivée)."""

    def __init__(self, tf):
        self.a, self.b = tf - SLOW_BEFORE, tf + SLOW_AFTER
        self.len = (self.b - self.a) / SLOW

    def to_sim(self, v):
        t = v - PRE
        if t < self.a:
            return t
        if t < self.a + self.len:
            return self.a + (t - self.a) * SLOW
        return self.b + t - self.a - self.len

    def to_video(self, s):
        if s < self.a:
            return PRE + s
        if s < self.b:
            return PRE + self.a + (s - self.a) / SLOW
        return PRE + self.a + self.len + s - self.b


def _try(args):
    seed, order = args
    s = simulate(seed, order)
    if s["t_final"] is None:
        return seed, None, 0, None, []
    total = Clock(s["t_final"]).to_video(s["t_final"] + END_HOLD)
    marks = s["opened"] + [s["t_final"]]
    return seed, total, s["drama"], MARBLES[s["winner"]][0], [round(b - a, 1) for a, b in zip(marks, marks[1:])]


def find_seed(order, tmin, tmax, start, tries, verbose=False, exclude=()):
    best = None
    with Pool() as pool:
        for r in pool.imap_unordered(_try, [(s, order) for s in range(start, start + tries)]):
            if verbose:
                print(r)
            if r[1] is None or not tmin <= r[1] <= tmax or r[3] in exclude:
                continue
            score = r[2] - 0.15 * max(0, max(r[4]) - 10)
            if best is None or (score, -r[0]) > best[0]:
                best = ((score, -r[0]), r[0])
    if best is None:
        sys.exit("Aucune course dans cette durée : élargis --min/--max ou change --start.")
    return best[1]


# ---------------------------------------------------------------- audio
SR = 44100
# thème de Grieg en demi-tons au-dessus de la tonique (None = silence), 8 croches par mesure
_A = [0, 2, 3, 5, 7, 3, 7, None, 6, 2, 6, None, 5, 1, 5, None, 0, 2, 3, 5, 7, 3, 7, 12, 10, 7, 3, 7, 10, None, None, None]
_B = [7, 9, 11, 12, 14, 11, 14, None, 15, 11, 15, None, 14, 11, 14, None, 7, 9, 11, 12, 14, 11, 14, None, 15, 11, 15, None, 14, None, None, None]
THEME = _A + _A + _B + _B
TONIC = 123.47                      # si


def hz(semi, base=TONIC):
    return base * 2 ** (semi / 12)


def tone(freq, dur, partials, vel=1.0):
    t = np.arange(int(SR * dur)) / SR
    s = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * k) for r, a, k in partials)
    return s * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.02) * vel


def noise(rng, dur, smooth, decay, vel):
    n = int(SR * dur)
    s = np.convolve(rng.standard_normal(n), np.ones(smooth) / smooth ** 0.5, mode="same")
    return s * np.exp(-np.arange(n) / SR * decay) * vel


def kick(vel, f0=150, f1=45, dur=0.35):
    t = np.arange(int(SR * dur)) / SR
    return np.sin(2 * np.pi * (f1 * t + (f0 - f1) / 30 * (1 - np.exp(-30 * t)))) * np.exp(-t * 10) * vel


PLUCK = [(1, 1, 7), (2, 0.6, 10), (3, 0.4, 13), (4, 0.22, 17), (5, 0.12, 22)]
MARIMBA = [(1, 1, 11), (3.93, 0.3, 26), (9.2, 0.1, 45)]
GLASS = [(1, 1, 5), (2.76, 0.45, 9), (5.4, 0.2, 14)]


def build_audio(sim, clock, total, path):
    buf = np.zeros((int(SR * (total + 5)), 2))
    rng = np.random.default_rng(4)

    def add(sig, t, pan=0.0):
        i = max(0, int(t * SR))
        j = min(len(buf), i + len(sig))
        if j > i:
            buf[i:j, 0] += sig[: j - i] * (1 - 0.5 * max(0, pan))
            buf[i:j, 1] += sig[: j - i] * (1 + 0.5 * min(0, pan))

    # présentation : une note par bille, puis la chute
    for i in range(0 if SHORT else N):
        t = i * LINEUP_STEP
        add(tone(hz([0, 3, 7, 12, 15, 19, 24, 27, 31, 36, 39, 43][i % 12], TONIC * 2), 0.9, GLASS, 0.30), t)
        add(kick(0.35, 200, 80, 0.15), t)
    for k in range(0 if SHORT else 4):
        add(tone(hz(0, TONIC * 4), 0.08, [(1, 1, 30)], 0.13), N * LINEUP_STEP + 0.2 + k * 0.25)
    n = int(SR * DROP)
    tt = np.arange(n) / SR
    add(np.sin(2 * np.pi * np.cumsum(700 * np.exp(-tt * 2.4)) / SR) * np.sin(np.pi * tt / DROP) * (0 if SHORT else 0.16), LINEUP)
    add(np.convolve(rng.standard_normal(n), np.ones(10) / 3.2, mode="same") * np.sin(np.pi * tt / DROP) ** 2 * (0 if SHORT else 0.13), LINEUP)
    go = max(0.0, clock.to_video(START))
    for k in range(0 if SHORT else 3):
        add(tone(hz(0, TONIC * 4), 0.25, PLUCK, 0.34), go - (3 - k) * COUNT)
    add(tone(hz(12, TONIC * 4), 0.7, PLUCK, 0.38), go)
    if SHORT:
        add(kick(1.0, 200, 45, 0.6), 0)

    # musique : part doucement, accélère et monte d'une octave
    end = clock.to_video(clock.a)
    t, k, chords = go, 0, []
    bank = {}

    def note(f, dur, part, key):
        if (f, key) not in bank:
            bank[f, key] = tone(f, dur, part)
        return bank[f, key]

    while t < end - 0.04:
        x = (t - go) / (end - go)
        d = 60 / ((150 if CALM else 176 if SHORT else 138) + (64 if SHORT else 92) * x ** 1.3) / 2
        s = THEME[k % len(THEME)]
        up = (k // len(THEME)) % 2 or x > 0.62
        dom = (k // 32) % 4 >= 2
        chords.append((t, dom))
        vel = 0.13 + 0.10 * x
        if s is not None:
            add(note(hz(s, TONIC * (2 if up else 1)), 0.5, PLUCK, 0) * vel * 0.8, t, -0.2)
            add(note(hz(s, TONIC * (4 if up else 2)), 0.5, PLUCK, 0) * vel, t, 0.2)
        if k % 2 == 0:
            f = hz((7 if dom else 0) + (7 if k % 4 == 2 else 0), TONIC / 2)
            add(note(f, 0.4, PLUCK, 1) * (0.20 + 0.10 * x), t)
            add(kick(0.18 + 0.22 * x), t)
        if x > 0.35:
            add(noise(rng, 0.05, 1, 80, 0.025 + 0.03 * x), t + (d / 2 if x > 0.75 else 0))
        t += d
        k += 1
    ct = [c[0] for c in chords]

    # chocs : bois et verre, toujours accordés sur l'harmonie du moment
    last = {}
    for e in sim["events"]:
        tv = clock.to_video(e[0])
        if e[1] == "hit":
            _, _, i, tag, x, _, J = e
            if tv - last.get(i, -1) < 0.07:
                continue
            last[i] = tv
            pan = (x - W / 2) / (W / 2)
            if tv < go:
                add(tone(hz(12, TONIC * 2), 0.15, MARIMBA, 0.10 * J), tv, pan)
                continue
            dom = chords[max(0, bisect_right(ct, tv) - 1)][1] if chords else False
            tri = [7, 11, 14, 19] if dom else [0, 7, 12, 15]
            if isinstance(tag, tuple) and tag[0] == "b":
                add(tone(hz(tri[i % 4], TONIC * 4), 0.5, GLASS, 0.17), tv, pan)
                add(kick(0.25, 260, 110, 0.12), tv, pan)
            elif isinstance(tag, tuple):
                add(tone(hz(tri[(i + tag[1]) % 4], TONIC * 4), 0.35, MARIMBA, 0.05 + 0.12 * J), tv, pan)
            else:
                add(tone(hz(tri[i % 4], TONIC * 2), 0.12, MARIMBA, 0.03 + 0.06 * J), tv, pan)
        elif e[1] == "pass":
            add(tone(hz(12 + [0, 3, 7, 12, 15, 19, 24][min(6, e[5] - 1)], TONIC * 2), 0.6, GLASS, 0.13), tv)
        elif e[1] == "out":
            if last.get("out") == tv:                 # un seul choc par porte, même si plusieurs billes sortent
                continue
            last["out"] = tv
            add(kick(0.9, 190, 38, 0.8), tv)
            add(noise(rng, 0.9, 9, 6, 0.17), tv)
            tt = np.arange(int(SR * 0.5)) / SR
            add(np.tanh(2 * np.sin(2 * np.pi * np.cumsum(330 * np.exp(-tt * 3)) / SR)) * np.exp(-tt * 5) * 0.15, tv)
        elif e[1] == "gate" and e[2]:
            add(noise(rng, 0.25, 5, 14, 0.12), tv)
            add(tone(hz(12, TONIC * 4), 0.4, PLUCK, 0.16), tv)
        elif e[1] == "win":
            d = tv - end                              # montée pendant le ralenti
            tt = np.arange(int(SR * d)) / SR
            add(np.sin(2 * np.pi * np.cumsum(90 + 300 * (tt / d) ** 2) / SR) * (tt / d) ** 2 * 0.22, end)
            add(kick(1.2, 200, 36, 1.0), tv)
            add(noise(rng, 1.6, 12, 3.5, 0.22), tv)
            for j, s in enumerate([0, 4, 7, 12, 16, 19, 24, 28]):   # accord majeur final
                add(tone(hz(s, TONIC * 2), 2.6, GLASS, 0.22), tv + WIN_DELAY + j * 0.075)
            if SHORT:                                 # le rythme continue pour enchaîner sur la boucle
                b, j = tv + WIN_DELAY, 0
                while b < total - 0.05:
                    if j % 2 == 0:
                        add(tone(hz(0 if j % 4 == 0 else 7, TONIC / 2), 0.4, PLUCK, 0.28), b)
                        add(kick(0.36), b)
                    add(tone(hz([0, 4, 7, 12, 7, 4, 7, 11][j % 8], TONIC * 2), 0.4, PLUCK, 0.17), b, 0.2)
                    b, j = b + 0.15, j + 1
            add(tone(TONIC, 2.6, [(1, 1, 1.6), (2, 0.5, 2), (3, 0.3, 3)], 0.26), tv + WIN_DELAY)
    m = int(SR * 1.0)
    ir = np.random.default_rng(7).standard_normal((m, 2)) * np.exp(-np.arange(m) / SR * 6.5)[:, None] * 0.018
    ir[0] = 1.0
    nfft = 1 << (len(buf) + m).bit_length()
    wet = np.fft.irfft(np.fft.rfft(buf, nfft, axis=0) * np.fft.rfft(ir, nfft, axis=0), nfft, axis=0)[: int(SR * total)]
    wet = np.tanh(wet * 0.75 / np.percentile(np.abs(wet), 99.8))     # limiteur doux
    wet *= 0.72 / np.abs(wet).max()
    fade = int(SR * (0.08 if SHORT else 0.3))
    wet[-fade:] *= np.linspace(1, 0, fade)[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((wet * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- dessin
COUNT = 0.5
GS = 4
ADD = pygame.BLEND_ADD
LOOP = 16                           # images de fondu entre la fin et le début
OPEN_R = (92, 70)                   # rayon à la première image de la version courte (8 ou 12 billes)
CY = 1050                           # hauteur d'écran visée par la caméra
_fonts, _texts = {}, {}
G = {}


def text(txt, size, col=(255, 255, 255), outline=6):
    key = (txt, size, col, outline)
    if key not in _texts:
        if size not in _fonts:
            path = next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)
            _fonts[size] = pygame.font.Font(path, size)
        base = _fonts[size].render(txt, True, col)
        s = pygame.Surface((base.get_width() + 2 * outline, base.get_height() + 2 * outline), pygame.SRCALPHA)
        sh = _fonts[size].render(txt, True, (0, 0, 0))
        for i in range(20 if outline else 0):
            a = i * math.pi / 10
            s.blit(sh, (outline + math.cos(a) * outline, outline + math.sin(a) * outline))
        s.blit(base, (outline, outline))
        _texts[key] = s
    return _texts[key]


def put(dst, s, x, y, scale=1.0, alpha=255):
    if scale != 1.0:
        s = pygame.transform.smoothscale_by(s, max(0.02, scale))
    if alpha < 255:
        s = s.copy()
        s.set_alpha(max(0, int(alpha)))
    dst.blit(s, (round(x - s.get_width() / 2), round(y - s.get_height() / 2)))


def flag(name, x, y):
    """Couleur du drapeau (simplifié pour un rond) en chaque point, x et y entre -1 et 1."""
    out = np.zeros(x.shape + (3,))
    white, d = (255, 255, 255), np.hypot(x, y)

    def fill(mask, col):
        out[mask] = col

    if name == "USA":
        fill(x > -9, white)
        fill(np.floor((y + 1) / 2 * 9) % 2 == 0, (215, 35, 55))
        k = (x < 0.12) & (y < 0.11)
        fill(k, (40, 65, 165))
        for a in range(4):
            for b in range(4):
                fill(k & (np.hypot(x + 0.86 - a * 0.27 - (b % 2) * 0.13, y + 0.84 - b * 0.26) < 0.065), white)
    elif name == "BRAZIL":
        fill(x > -9, (0, 165, 70))
        fill(np.abs(x) / 0.88 + np.abs(y) / 0.70 < 1, (255, 223, 0))
        fill(d < 0.36, (20, 45, 140))
        fill((d < 0.36) & (np.abs(np.hypot(x + 0.12, y - 0.75) - 0.72) < 0.045), white)
    elif name == "UK":
        fill(x > -9, (15, 40, 130))
        diag = np.minimum(np.abs(x - y), np.abs(x + y)) / math.sqrt(2)
        fill(diag < 0.17, white)
        fill(diag < 0.07, (215, 25, 50))
        cross = np.minimum(np.abs(x), np.abs(y))
        fill(cross < 0.27, white)
        fill(cross < 0.16, (215, 25, 50))
    elif name == "INDIA":
        fill(y > -9, white)
        fill(y < -0.33, (255, 145, 40))
        fill(y > 0.33, (20, 150, 30))
        a = np.arctan2(y, x)
        fill((np.abs(d - 0.235) < 0.035) | (d < 0.05) | ((d < 0.235) & (np.cos(12 * a) > 0.80)), (15, 20, 145))
    elif name == "MEXICO":
        fill(x > -9, white)
        fill(x < -0.36, (0, 125, 80))
        fill(x > 0.36, (210, 20, 45))
        fill(np.hypot(x / 0.9, y + 0.02) < 0.20, (135, 85, 35))
        fill((np.abs(d - 0.27) < 0.035) & (y > 0.02), (60, 140, 60))
    elif name == "GERMANY":
        fill(y > -9, (221, 0, 0))
        fill(y < -0.33, (28, 28, 32))
        fill(y > 0.33, (255, 206, 0))
    elif name == "FRANCE":
        fill(x > -9, white)
        fill(x < -0.33, (20, 60, 175))
        fill(x > 0.33, (235, 40, 55))
    elif name == "JAPAN":
        fill(x > -9, white)
        fill(d < 0.52, (200, 10, 50))
    return out


def marble_layers(i, r):
    """(texture qui tourne, éclairage fixe) pour la bille i."""
    name, c1, c2, kind = MARBLES[i]
    n = int(r) + 3
    yy, xx = np.mgrid[-n:n, -n:n] + 0.5
    d, a = np.hypot(xx, yy), np.arctan2(yy, xx)
    q = np.clip(d / r, 0, 1)
    bulge = np.arcsin(q) / (np.pi / 2)                   # effet sphère
    u, v = np.cos(a) * bulge, np.sin(a) * bulge
    f = np.zeros(q.shape)
    if kind == "flag":
        pass
    elif kind[:5] == "glyph":                               # symbole blanc sur bille colorée
        path = next((p for p in SYMBOL_FONTS if os.path.exists(p)), None)
        g = pygame.font.Font(path, int(r * 5)).render(kind[5:], True, (255, 255, 255))
        g = g.subsurface(g.get_bounding_rect())
        g = pygame.transform.smoothscale_by(g, 1.12 * r / max(g.get_size()))
        layer = pygame.Surface((2 * n, 2 * n), pygame.SRCALPHA)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):       # trait épaissi pour rester lisible en petit
            layer.blit(g, (n - g.get_width() / 2 + dx * r * 0.035, n - g.get_height() / 2 + dy * r * 0.035))
        cover = pygame.surfarray.array_alpha(layer).T / 255.0
        f, c1 = (cover - 0.5) * 14 / r, dim(c1, 0.72)
    elif kind == "swirl":
        f = np.sin(3 * a + 7 * bulge)
    elif kind == "stripes":
        f = np.sin(u * 8.5 + 0.6 * np.sin(v * 5))
    elif kind == "spots":
        f = np.full(q.shape, -1.0)
        for j in range(7):
            ang, rad = j * math.pi / 3, 0.0 if j == 6 else 0.62
            f = np.maximum(f, 1 - np.hypot(u - math.cos(ang) * rad, v - math.sin(ang) * rad) / 0.115)
    else:
        f = 0.50 + 0.20 * np.cos(5 * a) - bulge
        f = f * 8
    m = np.clip(f * r / 14 + 0.5, 0, 1)[..., None]
    rgb = np.array(c1, float) * (1 - m) + np.array(c2, float) * m
    if kind == "flag":                                   # suréchantillonné 4x, bombé doucement
        ys, xs = (np.mgrid[-4 * n:4 * n, -4 * n:4 * n] + 0.5) / (4 * r)
        ds = np.minimum(np.hypot(xs, ys), 1)
        k = 0.85 + 0.15 * ds ** 2
        rgb = flag(name, xs * k, ys * k).reshape(2 * n, 4, 2 * n, 4, 3).mean((1, 3))
    rgb *= (1.05 - 0.50 * q ** 3)[..., None]
    alpha = np.clip(r - d + 0.5, 0, 1)
    tex = pygame.Surface((2 * n, 2 * n), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(tex)[:] = np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1)
    pygame.surfarray.pixels_alpha(tex)[:] = (alpha * 255).astype(np.uint8).T
    hi = np.exp(-(((xx + r * 0.32) / (r * 0.30)) ** 2 + ((yy + r * 0.48) / (r * 0.20)) ** 2)) * 0.85
    rim = np.clip(1 - np.abs(d - (r - r * 0.05)) / (r * 0.06 + 0.5), 0, 1) * 0.75
    lum = pygame.Surface((2 * n, 2 * n), pygame.SRCALPHA)
    lum.fill((255, 255, 255, 0))
    pygame.surfarray.pixels3d(lum)[:] = np.array(mix(c1, (255, 255, 255), 0.75), np.uint8)
    pygame.surfarray.pixels_alpha(lum)[:] = (np.clip(np.maximum(hi, rim), 0, 1) * alpha * 255).astype(np.uint8).T
    return tex, lum


def draw_marble(dst, glow, i, x, y, r, ang, heat=0.30):
    if MARBLES[i][3][:5] in ("flag", "glyph"):                          # un drapeau se balance sans se retourner, sinon on le confond
        ang = 0.38 * math.sin(ang)
    base = min((b for b in G["marb"] if b >= r - 0.5), default=max(G["marb"]))
    tex, lum = G["marb"][base][i]
    k = r / base
    put(dst, pygame.transform.rotozoom(tex, -math.degrees(ang), k), x, y)
    put(dst, lum if abs(k - 1) < 0.01 else pygame.transform.smoothscale_by(lum, k), x, y)
    pygame.draw.circle(glow, dim(MARBLES[i][1], heat), (x / GS, y / GS), r / GS + 3)


def spinner_sprite(ln, col):
    n = int(ln + 24) * 2
    s = pygame.Surface((2 * n, 2 * n), pygame.SRCALPHA)
    for a in (0, math.pi / 2):
        v = (math.cos(a) * ln * 2, math.sin(a) * ln * 2)
        for w, c in ((20, col), (9, mix(col, (255, 255, 255), 0.7))):
            pygame.draw.line(s, c, (n - v[0], n - v[1]), (n + v[0], n + v[1]), w * 2)
            for q in (-1, 1):
                pygame.draw.circle(s, c, (n + q * v[0], n + q * v[1]), w)
    pygame.draw.circle(s, (255, 255, 255), (n, n), 26)
    pygame.draw.circle(s, dim(col, 0.4), (n, n), 14)
    return pygame.transform.smoothscale_by(s, 0.5)


TILE_TOP = -1100


def static_layer(c):
    """Le parcours fixe, dessiné une fois en double résolution puis lissé, halo compris."""
    h = int(c.bottom - TILE_TOP)
    out = pygame.Surface((W, h))
    sec_of = lambda y: max(0, bisect_right(c.tops, y) - 1)
    th = 1000
    pad = 80
    for y0 in range(0, h, th):
        big = pygame.Surface((W * 2, (th + 2 * pad) * 2))
        gl = pygame.Surface((W // GS, (th + 2 * pad) // GS))
        oy = TILE_TOP + y0 - pad

        def P(x, y):
            return (x * 2, (y - oy) * 2)

        def Q(x, y):
            return (x / GS, (y - oy) / GS)

        def inside(a, b):
            return b > oy - 20 and a < oy + th + 2 * pad + 20

        def bar(ax, ay, bx, by, r, col, g=0.55):
            if not inside(min(ay, by), max(ay, by)):
                return
            for rr, cc in ((r, col), (r * 0.4, mix(col, (255, 255, 255), 0.75))):
                dx, dy = bx - ax, by - ay
                d = math.hypot(dx, dy) or 1
                nx, ny = -dy / d * rr, dx / d * rr
                pygame.draw.polygon(big, cc, [P(ax + nx, ay + ny), P(bx + nx, by + ny), P(bx - nx, by - ny), P(ax - nx, ay - ny)])
                pygame.draw.circle(big, cc, P(ax, ay), rr * 2)
                pygame.draw.circle(big, cc, P(bx, by), rr * 2)
            pygame.draw.line(gl, dim(col, g), Q(ax, ay), Q(bx, by), 5)

        # fond de couloir légèrement teinté, avec points de repère pour sentir la vitesse
        for yy in range(int(oy) // 90 * 90, int(oy + th + 2 * pad) + 90, 90):
            col = c.colors[sec_of(yy) + 1] if yy > 0 else c.colors[1]
            for xx in range(90, W, 90):
                pygame.draw.circle(big, dim(col, 0.13), P(xx, yy), 5)
        edges = [TILE_TOP + 100] + c.tops[1:] + [c.floor]
        for a, b, col in zip(edges, edges[1:], c.colors[1:]):
            for x in (XL - 9, XR + 9):
                bar(x, a, x, b, 9, col)
        for ax, ay, bx, by, r, s in c.segs:
            bar(ax, ay, bx, by, r, c.colors[max(1, s)])
        for x, y, r, s in c.pegs:
            if inside(y - r, y + r):
                col = c.colors[s]
                pygame.draw.circle(big, col, P(x, y), r * 2)
                pygame.draw.circle(big, mix(col, (255, 255, 255), 0.75), P(x - r * 0.2, y - r * 0.2), r)
                pygame.draw.circle(gl, dim(col, 0.6), Q(x, y), r / GS + 2)
        bar(XL, c.floor + 9, XR, c.floor + 9, 9, c.colors[-1])
        # ligne d'arrivée en damier
        if inside(c.finish - 40, c.finish + 40):
            for j in range(2):
                for q in range(25):
                    if (j + q) % 2 == 0:
                        x, y = XL + q * 40, c.finish - 40 + j * 40
                        pygame.draw.rect(big, (245, 245, 255), (*P(x, y), 80, 80))
                        pygame.draw.rect(gl, (70, 70, 80), (*Q(x, y), 10, 10))
        tile = pygame.transform.smoothscale(big, (W, th + 2 * pad))
        g = pygame.transform.smoothscale(pygame.transform.gaussian_blur(gl, 6), (W, th + 2 * pad))
        tile.blit(g, (0, 0), special_flags=ADD)
        out.blit(tile, (0, y0), (0, pad, W, th))
    return out


def plan_camera(sim, clock, n_frames):
    """Caméra, classement animé : calculés dans l'ordre, une fois pour toutes les images."""
    c, fr = sim["course"], sim["frames"]
    cam, vel = (-50.0 if SHORT else -330.0), 0.0
    slots = np.zeros(N)
    for k, i in enumerate(sim["ranks"][0]):
        slots[i] = k
    cams, chips = [], []
    marks = sim["opened"]
    for f in range(n_frames):
        t = clock.to_sim(f / FPS)
        if t >= 0:
            q = min(len(fr) - 1, int(t * REC))
            ys = {i: p[1] for i, p in fr[q].items()}
            lead = max(ys.values())
            k = bisect_right(marks, t)
            if k == 0:
                want = -330.0
            elif sim["t_final"] < t:
                want = c.finish + 120
            elif k == len(c.lines):                     # finale : on suit la tête
                y2 = sorted(ys.values())[-2] if len(ys) > 1 else lead
                want = min(0.65 * lead + 0.35 * max(y2, lead - 900) + 90, c.finish + 40)
            else:                                       # sinon la bataille pour ne pas finir dernier
                lead = min(lead, c.lines[k - 1] + 150)
                want = 0.5 * lead + 0.5 * max(min(ys.values()), lead - 1150) + 40
            w = 4.2                                     # ressort amorti
            vel += (w * w * (want - cam) - 2 * w * vel) / FPS
            cam += vel / FPS
            rk = sim["ranks"][min(q, len(sim["ranks"]) - 1)]
            for s, i in enumerate(rk):
                slots[i] += (s - slots[i]) * 0.16
        cams.append(cam)
        chips.append(slots.copy())
    return cams, chips


def init_render(sim, total, n_frames, static, cams, chips):
    pygame.font.init()
    bg = pygame.Surface((W, H))
    for y in range(H):
        bg.fill(mix(BG_TOP, BG_BOT, y / H), (0, y, W, 1))
    c = sim["course"]
    hits = [e for e in sim["events"] if e[1] == "hit"]
    G.update(sim=sim, c=c, bg=bg, static=static, cams=cams, chips=chips, total=total,
             clock=Clock(sim["t_final"]), hits=hits, hit_t=[e[0] for e in hits],
             marb={r: [marble_layers(i, r) for i in range(N)] for r in (R, 100, 210)},
             spin=[spinner_sprite(s[2], c.colors[s[5]]) for s in c.spinners],
             outs={o[1]: o for o in sim["outs"]},
             big=[e for e in sim["events"] if e[1] in ("out", "win", "pass")])


def sample(t):
    fr = G["sim"]["frames"]
    f = min(max(0, t) * REC, len(fr) - 1.001)
    a, b, k = fr[int(f)], fr[int(f) + 1], f - int(f)
    out = {}
    for i, (x, y, g) in a.items():
        x2, y2, g2 = b.get(i, (x, y, g))
        out[i] = (x + (x2 - x) * k, y + (y2 - y) * k, g + (g2 - g) * k)
    return out


def sparks(dst, glow, seed, x, y, age, cols, n, vmax, life, size, grav=700):
    rng = random.Random(seed)
    for _ in range(n):
        a, v = rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 1) * vmax
        lf, sz, col = life * rng.uniform(0.5, 1), rng.uniform(0.5, 1.2) * size, rng.choice(cols)
        if age >= lf:
            continue
        k, s = 1 - age / lf, (1 - math.exp(-3 * age)) / 3
        px, py = x + math.cos(a) * v * s, y + math.sin(a) * v * s + grav * age * age / 2
        c = dim(col, min(1, 1.6 * k))
        pygame.draw.circle(dst, c, (px, py), max(1, sz * (0.4 + 0.6 * k)))
        pygame.draw.circle(glow, dim(c, 0.6), (px / GS, py / GS), max(1, sz / GS))


CARD_H = 292


def card_pos(i):
    return W / 2 + (i % COLS - (COLS - 1) / 2) * (1020 / COLS), 545 + (i // COLS) * 322


def draw_frame(f):
    """Une image ; en version courte, les dernières se fondent dans la première pour que la boucle soit invisible."""
    data = _draw(f)
    left = len(G["cams"]) - f
    if SHORT and left <= LOOP and f > LOOP:
        if "first" not in G:
            G["first"] = np.frombuffer(_draw(0), np.uint8).astype(np.uint16)
        k = int(256 * ease(1 - (left - 1) / LOOP))
        data = ((np.frombuffer(data, np.uint8) * np.uint16(256 - k) + G["first"] * np.uint16(k)) >> 8).astype(np.uint8).tobytes()
    return data


def _draw(f):
    sim, c, clock = G["sim"], G["c"], G["clock"]
    v = f / FPS
    t = clock.to_sim(v)
    tf, win = sim["t_final"], sim["winner"]
    scr = G["bg"].copy()
    glow = pygame.Surface((W // GS, H // GS))
    top = G["cams"][f] - CY                              # monde -> écran : y - top
    intro_off = 0.0
    if v < PRE:                                          # la caméra plonge vers le départ
        intro_off = -2300 * (1 - ease((v - LINEUP) / DROP))
        top += intro_off
    shake = 0.0
    for e in G["big"]:
        if e[1] != "pass" and 0 <= t - e[0] < 1:
            shake += (16 / max(sim["quota"]) if e[1] == "out" else 24) * math.exp(-(v - clock.to_video(e[0])) * 8)
    rj = random.Random(f)
    ox, top = rj.uniform(-shake, shake), top + rj.uniform(-shake, shake)

    # --- parcours fixe
    scr.blit(G["static"], (ox, TILE_TOP - top), special_flags=ADD)
    vis = lambda y, m=80: -m < y - top < H + m
    # --- portes et lignes laser
    for k, g in enumerate(c.gates):
        if not vis(g) or (SHORT and k == 0):
            continue
        q = 0.0
        if k < len(sim["opened"]) and t > sim["opened"][k]:
            q = min(1, (t - sim["opened"][k]) / 0.18)
        x0 = W / 2 - GATE_W / 2 + ox
        w = GATE_W / 2 * (1 - q)
        if w > 2:
            col = (255, 255, 255)
            for x in (x0, x0 + GATE_W - w):
                pygame.draw.rect(scr, col, (x, g - top, w, 18), border_radius=6)
                pygame.draw.rect(glow, (120, 120, 140), (x / GS, (g - top) / GS, w / GS, 5))
    act = bisect_right(sim["opened"], t)
    for k, y in enumerate(c.lines[:-1]):
        if vis(y):
            on = k == act - 1
            out_t = sim["closed"][k]
            hot = 0.75 + 0.25 * math.sin(v * 12) if on else (0.25 if t < out_t else 0.0)
            if t >= out_t:
                hot = 1.4 * math.exp(-(t - out_t) * 5)
            if hot > 0.03:
                for x in range(XL + 6, XR - 20, 48):
                    pygame.draw.rect(scr, dim(RED, hot), (x + ox, y - top - 3, 30, 6), border_radius=3)
                pygame.draw.line(glow, dim(RED, 0.6 * hot), (XL / GS, (y - top) / GS), (XR / GS, (y - top) / GS), 5)
                if on and t < out_t:
                    s = text("SAFE ZONE", 34, (130, 255, 150), 4)
                    put(scr, s, W / 2 + ox, y - top + 38, alpha=200)
    # --- éléments mobiles
    tm = max(0, t)
    for h in c.holes:
        if vis(h[0]):
            x0, col = hole_x(h, tm), c.colors[h[6]]
            for a, b in plates(h):
                a, b = max(XL, x0 + a - 10), min(XR, x0 + b + 10)
                if b - a > 4:
                    y = h[0] - top
                    pygame.draw.rect(scr, col, (a + ox, y - 10, b - a, 20), border_radius=10)
                    if b - a > 20:
                        pygame.draw.rect(scr, mix(col, (255, 255, 255), 0.7), (a + 7 + ox, y - 4, b - a - 14, 8), border_radius=4)
                    pygame.draw.line(glow, dim(col, 0.55), (a / GS, y / GS), (b / GS, y / GS), 6)
    for k, s in enumerate(c.spinners):
        if vis(s[1], 260):
            ang = s[4] + s[3] * tm
            spr = pygame.transform.rotozoom(G["spin"][k], -math.degrees(ang), 1)
            x, y = s[0] + ox, s[1] - top
            put(scr, spr, x, y)
            for q in (0, math.pi / 2):
                dx, dy = math.cos(ang + q) * s[2], math.sin(ang + q) * s[2]
                pygame.draw.line(glow, dim(c.colors[s[5]], 0.5), ((x - dx) / GS, (y - dy) / GS), ((x + dx) / GS, (y + dy) / GS), 6)
    # --- chocs récents : obstacles qui s'allument
    lit = {}
    for e in G["hits"][bisect_left(G["hit_t"], t - 0.35):bisect_right(G["hit_t"], t)]:
        if isinstance(e[3], tuple):
            lit[e[3]] = (t - e[0], e[2], e[6])
        if t - e[0] < 0.3 and vis(e[5]) and e[6] > 0.35:
            sparks(scr, glow, int(e[0] * 1e4) + e[2], e[4] + ox, e[5] - top, t - e[0], [MARBLES[e[2]][1]], 6, 330, 0.3, 4)
    for k, (x, y, r, s) in enumerate(c.bumpers):
        if vis(y):
            age, who, _ = lit.get(("b", k), (9, 0, 0))
            p = math.exp(-age * 9)
            col = c.colors[s]
            rr = r * (1 + 0.16 * p)
            pygame.draw.circle(scr, mix(dim(col, 0.42 if SHORT else 0.22), MARBLES[who][1], p), (x + ox, y - top), rr)
            pygame.draw.circle(scr, mix(col, (255, 255, 255), max(0.2, p)), (x + ox, y - top), rr, 9)
            pygame.draw.circle(scr, mix(dim(col, 0.6), (255, 255, 255), p), (x + ox, y - top), rr * 0.5, 5)
            pygame.draw.circle(glow, dim(mix(col, MARBLES[who][1], p), 0.35 + 0.65 * p), (x / GS, (y - top) / GS), rr / GS + 2, 0 if p > 0.1 else 6)
    for (kind, k), (age, who, J) in lit.items():
        if kind == "p" and vis(c.pegs[k][1]):
            x, y, r, _ = c.pegs[k]
            p = math.exp(-age * 9) * min(1, 0.3 + J)
            pygame.draw.circle(scr, mix(c.colors[c.pegs[k][3]], MARBLES[who][1], p), (x + ox, y - top), r * (1 + 0.5 * p))
            pygame.draw.circle(glow, dim(MARBLES[who][1], p), (x / GS, (y - top) / GS), r / GS + 5 * p)

    # --- billes
    if v < PRE:
        draw_intro(scr, glow, v, top, ox)
    else:
        pos = sample(t)
        for age_i in range(14, 0, -1):                   # traînées
            if t - age_i * 0.016 <= 0:
                continue
            for i, (x, y, _) in sample(t - age_i * 0.016).items():
                if i in pos and vis(y):
                    k = 1 - age_i / 15
                    pygame.draw.circle(scr, mix(BG_BOT, MARBLES[i][1], 0.42 * k), (x + ox, y - top), R * (0.35 + 0.5 * k))
        big = R                                          # version courte : les billes arrivent en gros plan
        if SHORT:
            big = R + (OPEN_R[N > 8] - R) * (1 - ease(v / 0.7))
        for i, (x, y, a) in pos.items():
            if vis(y) and not (i == win and v > clock.to_video(tf) + WIN_DELAY):
                draw_marble(scr, glow, i, x + ox, y - top, big, a)
        if THEME_SET["labels"] and t < tf:               # nom au-dessus de chaque bille, sauf si ça se chevauche
            for i, (x, y, a) in pos.items():
                if vis(y) and y - top > 500 and not any(
                        j != i and abs(p[0] - x) < R + 72 and -R - 62 < p[1] - y < 12 for j, p in pos.items()):
                    s = text(MARBLES[i][0], 34 if SHORT else 27, mix(MARBLES[i][1], (255, 255, 255), 0.6), 4)
                    put(scr, s, min(max(x, XL + 8 + s.get_width() / 2), XR - 8 - s.get_width() / 2), y - top - big - 20)
        # flèche pour les billes sorties de l'écran par le haut
        for i, (x, y, a) in pos.items():
            if y - top < 440 and t < tf and t > START:
                col = MARBLES[i][1]
                pygame.draw.polygon(scr, col, [(x, 452), (x - 20, 482), (x + 20, 482)])
                pygame.draw.polygon(scr, (255, 255, 255), [(x, 452), (x - 20, 482), (x + 20, 482)], 3)
        # --- éliminations et passages de ligne
        for e in G["big"]:
            age = v - clock.to_video(e[0])
            if e[1] == "out" and 0 <= age < 1.3:
                i, x, y = e[2], e[3] + ox, max(e[4] - top, 470)
                sparks(scr, glow, i, x, y, age, [MARBLES[i][1], MARBLES[i][2], (255, 255, 255)], 130, 1100, 1.2, 9)
                if age < 0.5:
                    q = age / 0.5
                    pygame.draw.circle(scr, dim(MARBLES[i][1], 1 - q), (x, y), R + 330 * (1 - (1 - q) ** 2), max(1, int(14 * (1 - q))))
            elif e[1] == "pass" and 0 <= age < 0.35:
                q = age / 0.35
                pygame.draw.circle(scr, dim(MARBLES[e[2]][1], 1 - q), (e[3] + ox, e[4] - top), R + 60 * q, max(1, int(8 * (1 - q))))

    g = pygame.transform.smoothscale(pygame.transform.gaussian_blur(glow, 7), (W, H))
    scr.blit(g, (0, 0), special_flags=ADD)

    if v >= LINEUP + DROP * 0.5:
        draw_hud(scr, f, v, t)
    if v >= PRE and t > tf:
        draw_win(scr, v, t, top, ox)
    return pygame.image.tobytes(scr, "RGB")


def draw_intro(scr, glow, v, top, ox):
    scroll = -2300 - (top - (G["cams"][0] - CY))         # les cartes appartiennent au décor
    base_y = 0 if v < LINEUP else scroll
    done = v - N * LINEUP_STEP
    for i in range(N):
        cx, cy = card_pos(i)
        name, col, _, _ = MARBLES[i]
        age = v - i * LINEUP_STEP
        on = math.exp(-age * 4.5) if age >= 0 else 0
        rect = pygame.Rect(0, 0, 1020 // COLS - (40 if COLS == 2 else 24), CARD_H)
        rect.center = (cx, cy + base_y)
        if rect.bottom > -50:
            pygame.draw.rect(scr, dim(col, 0.10 + 0.22 * on), rect, border_radius=40)
            pygame.draw.rect(scr, mix(dim(col, 0.55), (255, 255, 255), on * 0.8), rect, int(5 + 5 * on), border_radius=40)
            pygame.draw.rect(glow, dim(col, 0.25 + 0.6 * on), (rect.x / GS, rect.y / GS, rect.w / GS, rect.h / GS), 4, border_radius=10)
            s = text(name, 52, mix(col, (255, 255, 255), 0.45), 5)
            put(scr, s, cx, cy + 105 + base_y, min(1.0, (rect.w - 24) / s.get_width()))
    put(scr, text(G["sim"]["title"], 100), W / 2, 215 + base_y)
    put(scr, text(f"{N} start. Only 1 wins.", 52, (205, 200, 230), 5), W / 2, 312 + base_y)
    if done > 0:                                         # compte à rebours du choix
        k = max(0, 1 - done / (LINEUP - N * LINEUP_STEP))
        p = 1 + 0.05 * math.sin(done * 25)
        put(scr, text("Comment it NOW!", 62, (255, 235, 90), 6), W / 2, 1755 + base_y, p)
        pygame.draw.rect(scr, (60, 55, 90), (240, 1808 + base_y, 600, 14), border_radius=7)
        if k > 0.03:
            pygame.draw.rect(scr, (255, 235, 90), (240, 1808 + base_y, 600 * k, 14), border_radius=7)
    else:
        put(scr, text(THEME_SET["ask"], 56, (255, 255, 255), 5), W / 2, 1765 + base_y)
    for i in range(N):
        cx, cy = card_pos(i)
        col = MARBLES[i][1]
        age = v - i * LINEUP_STEP
        on = math.exp(-age * 4.5) if age >= 0 else 0
        # la bille : fixe dans sa carte, puis elle tombe vers sa place de départ
        sx, sy = G["sim"]["start"][i]
        delay = 0.035 * i
        u = min(1, max(0, (v - LINEUP - delay) / (DROP - delay)))
        ty = sy - (G["cams"][0] - CY)
        x = cx + (sx - cx) * ease(u)
        y = (cy - 32) + (ty - (cy - 32)) * (u * u if u < 1 else 1) + 90 * math.sin(math.pi * u) * (0.5 - (i // COLS) / 4)
        r = 84 * (1 + 0.17 * on) + (R - 84) * ease(u)
        ang = 1.5 * v + i if u == 0 else (1.5 * (LINEUP + delay) + i) * (1 - ease(u))
        for q in range(8, 0, -1):
            if u > 0.05:
                pygame.draw.circle(scr, mix(BG_BOT, col, 0.05 * (9 - q)), (x, y - q * 20 * u), r * (1 - q * 0.07))
        draw_marble(scr, glow, i, x + ox, y, r, ang, 0.25 + 0.5 * on)


def draw_hud(scr, f, v, t):
    sim, clock = G["sim"], G["clock"]
    a = 255 * ease((v - LINEUP - DROP * 0.5) / (DROP * 0.5))
    act = bisect_right(sim["opened"], t)
    final = act == len(G["c"].lines)
    ask = SHORT and v < 3.2
    s = pygame.Surface((W, 440), pygame.SRCALPHA)        # bandeau sombre : titre et classement lisibles
    for y in range(440):
        s.fill((4, 3, 12, int(min(1, (440 - y) / 110) * 225)), (0, y, W, 1))
    title = "FINAL: first one wins!" if final else ("Last one at each gate is OUT" if max(sim["quota"]) == 1 else "Last one at this gate is OUT") if sim["quota"][max(0, act - 1)] == 1 \
        else f"Last {sim['quota'][max(0, act - 1)]} at {'this' if CALM and len(set(sim['quota'][:-1])) > 1 else 'each'} gate are OUT"
    p = 1.0
    if final:
        p = 1 + 0.25 * math.exp(-(v - clock.to_video(sim["opened"][-1])) * 5)
    if ask:                                              # la question est là dès la première image
        put(s, text(THEME_SET["question"], 90, (255, 235, 90), 9), W / 2, 180)
    else:
        put(s, text(title, 60, (255, 225, 90) if final else (255, 255, 255)), W / 2, 185, p)
    slots = G["chips"][f]
    for i in sorted(range(N), key=lambda i: -slots[i]):
        x, y = 85 + slots[i] * 910 / (N - 1), 315
        out = G["outs"].get(i)
        dead = out is not None and t >= out[0]
        col = MARBLES[i][1]
        tex, lum = G["marb"][100][i]
        k = 0.40 if N <= 8 else 0.33
        if dead:
            pop = 1 + 0.6 * math.exp(-(t - out[0]) * 5)
            put(s, tex, x, y, k, 70)
            for q in (-1, 1):
                d = 27 * pop
                pygame.draw.line(s, RED, (x - d, y - q * d), (x + d, y + q * d), 9)
        else:
            put(s, tex, x, y, k)
            put(s, lum, x, y, k)
        put(s, text(MARBLES[i][0] if N <= 8 else MARBLES[i][0][:3], 24, (110, 105, 130) if dead else mix(col, (255, 255, 255), 0.5), 3), x, y + 62)
    if a < 255:
        s.set_alpha(int(a))
    scr.blit(s, (0, 0))
    ask_end = 1.8 if CALM else 2.6
    if SHORT and v < ask_end:
        put(scr, text(THEME_SET["title"] if CALM else "Pick one. FAST!", 70, (255, 255, 255), 8), W / 2, 495, 1 + 0.05 * math.sin(v * 16), 255 * min(1, (ask_end - v) / 0.3))
    # 3 2 1 GO
    q = (START - t) / COUNT
    if -1.4 < q <= 3 and not SHORT:
        n = math.ceil(q)
        txt = str(n) if n > 0 else "GO!"
        age = (n - q) if n > 0 else -q
        put(scr, text(txt, 300, (255, 255, 255) if n > 0 else (120, 255, 120), 12), W / 2, 860 if N <= 8 else 700,
            1 + 0.6 * math.exp(-age * 9), 255 * min(1, 3 * (1 - age / 1.4)))
    # élimination annoncée
    for k, tc in enumerate(sim["closed"]):
        age = v - clock.to_video(tc)
        size, step, life = (84, 92, 1.6 if CALM else 1.2) if SHORT else (104, 110, 1.5)
        if 0 <= age < life:
            who = [o[1] for o in sim["outs"] if o[0] == tc]
            sc = 1 + 0.7 * math.exp(-age * 11)
            al = 255 * min(1, (life - age) / 0.3)
            for q, i in enumerate(who):
                s = text(f"{MARBLES[i][0]} is OUT!", size, mix(MARBLES[i][1], (255, 255, 255), 0.25), 9)
                put(scr, s, W / 2, 560 + step * q, min(sc, (W - 80) / s.get_width()), al)
            put(scr, text(f"{N - sum(sim['quota'][:k + 1])} left", 58, (255, 255, 255), 6), W / 2, 545 + step * len(who), 1, al)


def draw_win(scr, v, t, top, ox):
    sim, clock = G["sim"], G["clock"]
    win = sim["winner"]
    name, col, c2, _ = MARBLES[win]
    age = v - clock.to_video(sim["t_final"])
    if age < 0.25:
        scr.fill((int(110 * (1 - age / 0.25)),) * 3, special_flags=ADD)
    k = ease((age - WIN_DELAY) / 0.55)
    if k <= 0:
        return
    scr.fill((int(255 - 200 * k),) * 3, special_flags=pygame.BLEND_MULT)
    x, y, a = sample(t)[win]
    px, py = x + ox + (W / 2 - x - ox) * k, y - top + (960 - y + top) * k
    b = age - WIN_DELAY - 0.3
    glow = pygame.Surface((W // GS, H // GS))
    for j in range(12):                                  # rayons tournants
        g = j * math.pi / 6 + v * 0.5
        pts = [(px / GS, py / GS)] + [((px + math.cos(g + q) * 1300) / GS, (py + math.sin(g + q) * 1300) / GS) for q in (-0.12, 0.12)]
        pygame.draw.polygon(glow, dim(col, 0.20 * k), pts)
    fx = pygame.Surface((W, H))
    if b > 0:
        cols = [m[1] for m in MARBLES]
        for j, (bx, by) in enumerate([(540, 960), (200, 700), (880, 760)]):
            if b > j * 0.45:
                sparks(fx, glow, 99 + j, bx, by, b - j * 0.45, cols, 130, 1700, 2.4, 11, 520)
    r = R + (205 - R) * k * (1 + 0.05 * math.sin(age * 6) * k)
    pygame.draw.circle(glow, dim(col, 0.8), (px / GS, py / GS), r / GS + 10)
    scr.blit(pygame.transform.smoothscale(pygame.transform.gaussian_blur(glow, 8), (W, H)), (0, 0), special_flags=ADD)
    scr.blit(fx, (0, 0), special_flags=ADD)
    draw_marble(scr, glow, win, px, py, min(r, 212), a + age * 1.2)
    if b > 0:
        sc = 1 + 0.6 * math.exp(-b * 9)
        s = text(f"{name} WINS!", 118 if SHORT else 140, mix(col, (255, 255, 255), 0.25), 11)
        put(scr, s, W / 2, 610, min(sc, (W - 70) / s.get_width()))
        if b > (0.25 if SHORT else 0.7):
            put(scr, text("Did you pick it?", 84, (255, 255, 255), 8), W / 2, 1330, 1 + 0.4 * math.exp(-(b - (0.25 if SHORT else 0.7)) * 9))
        if b > (0.6 if SHORT else 1.3):
            put(scr, text(THEME_SET["end"], 50, (205, 200, 230), 5), W / 2, 1430)


# ---------------------------------------------------------------- rendu
def render(seed, order, out, preview=False, still=None, title=None):
    sim = simulate(seed, order, record=True)
    if sim["t_final"] is None:
        sys.exit("Cette course ne se termine pas, essaie une autre graine.")
    sim["title"] = title or THEME_SET["title"]
    clock = Clock(sim["t_final"])
    total = clock.to_video(sim["t_final"] + END_HOLD)
    n_frames = int(total * FPS)
    print(f"Graine {seed} : {total:.1f} s, gagnante {MARBLES[sim['winner']][0]}, arrivée à {clock.to_video(sim['t_final']):.1f} s")
    for o in sim["outs"]:
        print(f"  {clock.to_video(o[0]):5.1f} s  {MARBLES[o[1]][0]} éliminée, à {o[2]:.0f} px de la ligne")
    pygame.font.init()
    args = (sim, total, n_frames, static_layer(sim["course"]), *plan_camera(sim, clock, n_frames))
    if still:
        init_render(*args)
        for s in still:
            img = pygame.image.frombytes(draw_frame(min(n_frames - 1, int(s * FPS))), (W, H), "RGB")
            pygame.image.save(img, f"{os.path.splitext(out)[0]}_{s:g}.jpg")
        return
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        build_audio(sim, clock, total, wav)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
             "-c:v", "libx264", "-preset", "veryfast" if preview else "medium", "-crf", "24" if preview else "19",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
            stdin=subprocess.PIPE)
        global _ARGS
        _ARGS = args                                     # transmis aux processus par fork quand c'est possible
        import multiprocessing as mp
        fork = "fork" in mp.get_all_start_methods()
        ctx = mp.get_context("fork") if fork else mp.get_context()
        payload = () if fork else (sim, total, n_frames, pygame.image.tobytes(args[3], "RGB"), args[3].get_size(), args[4], args[5])
        with ctx.Pool(initializer=_worker, initargs=payload) as pool:
            for i, data in enumerate(pool.imap(draw_frame, range(n_frames), chunksize=4)):
                ff.stdin.write(data)
                if i % 600 == 0:
                    print(f"  image {i}/{n_frames}", flush=True)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg a échoué.")
    print("Vidéo écrite :", out)


_ARGS = None


def _worker(*payload):
    if payload:                                          # Windows et macOS : on reconstruit la surface
        sim, total, n, raw, size, cams, chips = payload
        init_render(sim, total, n, pygame.image.frombytes(raw, size, "RGB"), cams, chips)
    else:
        init_render(*_ARGS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="graine fixe (sinon recherche automatique)")
    ap.add_argument("--start", type=int, default=0, help="première graine testée")
    ap.add_argument("--tries", type=int, default=300, help="nombre de courses simulées")
    ap.add_argument("--short", action="store_true", help="version courte, course lancée dès la première image")
    ap.add_argument("--calm", action="store_true", help="même ouverture que --short, mais plus lente et plus longue (35 à 50 s)")
    ap.add_argument("--min", type=float, default=None, help="durée minimale (s)")
    ap.add_argument("--max", type=float, default=None, help="durée maximale (s)")
    ap.add_argument("--order", default=None, help="ordre des sections avant la finale (5, ou 3 avec --short, 4 avec --calm)")
    ap.add_argument("--exclude", default="", help="gagnantes à éviter, ex. HONEY,ICE (pour varier d'une vidéo à l'autre)")
    ap.add_argument("--theme", default="classic", choices=THEMES, help="habillage des billes")
    ap.add_argument("--hue", type=float, default=0.0, help="décale les couleurs du parcours, de 0 à 1")
    ap.add_argument("--title", default=None, help="grand titre de la présentation")
    ap.add_argument("--out", default="marble_race.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide")
    ap.add_argument("--still", type=float, nargs="*", help="exporte seulement des images à ces instants (s)")
    a = ap.parse_args()
    globals().update(HUE=a.hue)
    set_theme(a.theme)
    set_short(a.short or a.calm, a.calm)
    a.min, a.max = a.min or (35 if CALM else 23 if SHORT else 62), a.max or (50 if CALM else 35 if SHORT else 76)
    order = (a.order or ("bumpers,spinners,pegs,holes" if CALM else "bumpers,holes,spinners" if SHORT else ORDER)).split(",")
    known = {"pegs", "ramps", "bumpers", "spinners", "holes"}
    want = 4 if CALM else 3 if SHORT else 5
    if len(order) != want or not set(order) <= known:
        ap.error(f"--order demande {want} sections parmi : {', '.join(sorted(known))}")
    if a.seed is None:
        a.seed = find_seed(order, a.min, a.max, a.start, a.tries, exclude=a.exclude.upper().split(","))
    render(a.seed, order, a.out, a.preview, a.still, a.title)


if __name__ == "__main__":
    main()
