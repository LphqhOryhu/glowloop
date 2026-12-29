#!/usr/bin/env python3
"""
Marble Race v2 : « Which country wins? »
Course de billes à élimination entre 8 pays. Vidéo TikTok verticale (1080x1920, 60 images/s) qui reboucle
sur sa première image.

La physique (pymunk, mêmes réglages que marble_race.py --calm) décide de tout : à chaque porte, la dernière
bille est éliminée, et la première des deux finalistes à passer la ligne gagne. Le script essaie beaucoup de
graines et garde la course la plus serrée, sans jamais regarder quel pays gagne.

La course retenue est enregistrée dans race_<graine>.npz : le rendu la relit, pour que l'autre machine
dessine exactement la même course (la physique peut diverger d'un système à l'autre).

Pour une autre vidéo de la série : changer COUNTRIES (et ajouter le drapeau dans FLAGS s'il manque).

Dépendances : pip install -r requirements.txt   (pymunk, skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
Police      : ../fonts/inter/Inter-ExtraBold.otf (fournie dans le dépôt)

Exemples :
    python marble_race_v2.py --seed 2627 --out marble_race_v2.mp4    # vidéo finale (course de race_2627.npz)
    python marble_race_v2.py --seed 2627 --frames 0,1,out1,7.5,22,final,win,last   # images PNG, sans ffmpeg
    python marble_race_v2.py --seed 2627 --wav son.wav               # son seul en WAV, sans ffmpeg
    python marble_race_v2.py --tries 3000                            # cherche la meilleure graine, puis rend
"""
import argparse
import colorsys
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from bisect import bisect_right
from multiprocessing import Pool

import numpy as np
import skia

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- la série : les pays de cette vidéo
COUNTRIES = ["FRANCE", "BELGIUM", "MOROCCO", "ALGERIA", "ITALY", "SPAIN", "USA", "BRAZIL"]
TITLE = "Which country wins?"

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
STEP, REC = 240, 120                 # pas physiques / positions enregistrées par seconde
# zones couvertes par l'interface de TikTok : rien d'important dedans
SAFE_TOP, SAFE_BOTTOM, SAFE_RIGHT = 150, 400, 140
XL, XR = 40.0, 940.0                 # murs du parcours (unités du monde = pixels à l'échelle 1)
MID = (XL + XR) / 2
N = len(COUNTRIES)
R = 42.0
GRAVITY, VMAX = 600.0, 900.0         # version « calm » de marble_race.py
GATE_W, HOLE_DX = 230.0, 230.0
BUMP_KICK, PAD_KICK = 560.0, 500.0
REOPEN = 0.5                         # la porte s'ouvre après l'élimination
SLOW_BEFORE, SLOW_AFTER, SLOW = 0.30, 0.08, 0.30     # ralenti à l'arrivée
WIN_DELAY, END_HOLD = 0.30, 2.7
START_Y, START_V = -305.0, 380.0     # centre du groupe au départ, déjà en chute
SECTIONS = ["bumpers", "chicane", "mills", "jumps", "plates", "pegs", "final"]
COURSE_VERSION = 1                   # à augmenter si le parcours ou la physique change


# ---------------------------------------------------------------- parcours
class Course:
    """Géométrie pure : sert à la physique et au dessin."""

    def __init__(self, seed):
        self.segs = []      # (ax, ay, bx, by, demi-épaisseur, section)
        self.pegs = []      # (x, y, r, section)
        self.bumpers = []   # (x, y, r, section)
        self.spinners = []  # (x, y, demi-longueur, vitesse, phase, section)
        self.holes = []     # (y, largeur, centre, amplitude, vitesse, phase, section)
        self.pads = []      # (ax, ay, bx, by, nx, ny, section) : tremplins, (nx, ny) vers le haut
        self.gates, self.lines, self.tops = [], [], [-2000.0]
        rg = self.rg = random.Random(seed * 31 + 5)
        y = 0.0
        for i, name in enumerate(SECTIONS):
            self.sec = i
            self.flip = rg.random() < 0.5
            y = getattr(self, "_" + name)(y)             # renvoie la hauteur de la ligne
            self.lines.append(y)
            if i < len(SECTIONS) - 1:
                self.funnel(y + 90, y + 330)
                y += 330
                self.gates.append(y)
                self.tops.append(y)
        self.finish = self.lines[-1]
        self.floor = self.finish + 640

    def mx(self, x):
        return 2 * MID - x if self.flip else x

    def seg(self, ax, ay, bx, by, r=9):
        self.segs.append((self.mx(ax), ay, self.mx(bx), by, r, self.sec))

    def wedge(self, y0, y1, w):
        """deux petits toits contre les murs : personne ne longe le bord"""
        for s in (-1, 1):
            wall = XL if s < 0 else XR
            self.segs.append((wall, y0, wall - s * w, y1, 9, self.sec))

    def funnel(self, y0, y1):
        for s in (-1, 1):
            wall = XL if s < 0 else XR
            self.segs.append((wall, y0, MID + s * (GATE_W / 2 + 9), y1, 9, self.sec))

    def peg_rows(self, y, rows):
        for row in range(rows):
            odd = row % 2
            for k in range(6 - odd):
                dx = (k - (5 - odd) / 2) * 160
                if abs(dx) > 390:                        # collé au mur : aucune bille ne peut se poser dessus
                    dx = math.copysign(425, dx)
                self.pegs.append((MID + dx, y + row * 138, 15, self.sec))

    def _bumpers(self, y):
        self.bumpers.append((MID, y + 50, 64, self.sec))         # juste sous les billes : premier choc immédiat
        for dx in (-225, 225):
            self.bumpers.append((MID + dx, y + 250, 58, self.sec))
        self.peg_rows(y + 415, 1)
        return y + 415 + 85

    def _chicane(self, y):
        for k in range(2):                               # deux pentes courtes et raides, en zigzag
            x0, x1 = (XL, XL + 410) if k % 2 == 0 else (XR, XR - 410)
            self.seg(x0, y + 110 + k * 255, x1, y + 110 + k * 255 + 250)
        return y + 110 + 255 + 250 + 85

    def _mills(self, y):
        d = -1 if self.flip else 1
        for j, dx in enumerate((-225, 225)):
            self.spinners.append((MID + dx, y + 230, 170, d * 2.3 * (1 if j else -1), self.rg.uniform(0, 3), self.sec))
        self.spinners.append((MID, y + 540, 190, d * 2.5, self.rg.uniform(0, 3), self.sec))
        return y + 540 + 190 + 60

    def _jumps(self, y):
        for cx, cy, tilt in ((MID - 30, y + 290, 12),):
            a = math.radians(tilt)
            dx, dy = math.cos(a) * 150, math.sin(a) * 150
            ax, ay, bx, by = self.mx(cx - dx), cy - dy, self.mx(cx + dx), cy + dy
            nx, ny = (by - ay), -(bx - ax)
            if ny > 0:
                nx, ny = -nx, -ny
            ln = math.hypot(nx, ny)
            self.pads.append((ax, ay, bx, by, nx / ln, ny / ln, self.sec))
        return y + 290 + 260

    def _plates(self, y):
        for row in range(2):
            self.holes.append((y + 170 + row * 250, 190, MID, 180, (1.55 + 0.1 * row) * (1 if row % 2 else -1),
                               self.rg.uniform(0, 6.28), self.sec))
        return y + 170 + 250 + 160

    def _pegs(self, y):
        self.peg_rows(y + 170, 3)
        return y + 170 + 3 * 138 + 10

    def _final(self, y):
        for j, dx in enumerate((-225, 225)):
            self.spinners.append((MID + dx, y + 230, 170, 2.6 * (1 if j else -1), self.rg.uniform(0, 3), self.sec))
        self.peg_rows(y + 470, 2)
        return y + 470 + 138 + 40


def plates(h):
    """Les trois plaques d'un étage mobile, séparées par deux trous."""
    g = h[1] / 2 + 10
    return [(-1300, -HOLE_DX - g), (-HOLE_DX + g, HOLE_DX - g), (HOLE_DX + g, 1300)]


def hole_x(h, t):
    return h[2] + h[3] * math.sin(h[4] * t + h[5])


def start_grid(rng):
    """Départ : les 8 billes groupées (3, 2, 3), pour tenir en gros plan sur la première image."""
    spots = [(MID + dx, START_Y + dy) for dy, xs in ((-125, (-110, 0, 110)), (0, (-55, 55)), (125, (-110, 0, 110))) for dx in xs]
    spots = [(x + rng.uniform(-6, 6), y + rng.uniform(-6, 6)) for x, y in spots]
    rng.shuffle(spots)                                   # la place de chaque pays dépend de la graine
    return spots


# ---------------------------------------------------------------- physique
def simulate(seed, record=False, max_time=70.0):
    import pymunk
    rng = random.Random(seed)
    c = Course(seed)
    sp = pymunk.Space()
    sp.gravity = (0, GRAVITY)
    sp.iterations = 15
    st = sp.static_body
    events = []
    now = [0.0]
    MARB, FIX, BUMP, PAD = 1, 2, 3, 4

    def stat(shape, kind=FIX, idx=None, e=0.55, f=0.25):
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
    for i, (ax, ay, bx, by, _, _, _) in enumerate(c.pads):
        stat(pymunk.Segment(st, (ax, ay), (bx, by), 10), PAD, ("j", i), e=0.5)
    for i, (x, y, ln, w, ph, _) in enumerate(c.spinners):
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position, b.angle, b.angular_velocity = (x, y), ph, w
        sp.add(b)
        for a in (0, math.pi / 2):
            v = (math.cos(a) * ln, math.sin(a) * ln)
            stat(pymunk.Segment(b, (-v[0], -v[1]), v, 10), idx=("s", i), e=0.4)
    kin = []
    for i, h in enumerate(c.holes):
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position = (hole_x(h, 0), h[0])
        sp.add(b)
        for x0, x1 in plates(h):
            stat(pymunk.Segment(b, (x0, 0), (x1, 0), 10), idx=("h", i), e=0.35, f=0.0)
        kin.append((b, h))
    gates = []
    for g in c.gates:
        s = pymunk.Segment(st, (MID - GATE_W / 2, g + 9), (MID + GATE_W / 2, g + 9), 10)
        stat(s, e=0.3)
        gates.append(s)

    grid = start_grid(rng)
    body = {}
    for i in range(N):
        b = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, R))
        b.position, b.velocity = grid[i], (rng.uniform(-60, 60), START_V)
        s = pymunk.Circle(b, R)
        s.elasticity, s.friction, s.collision_type, s.tag = 0.8, 0.25, MARB, i
        sp.add(b, s)
        body[i] = b
    v0 = [tuple(body[i].velocity) for i in range(N)]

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

    def bump(arb, space, data):                          # bumper : la bille repart toujours fort
        a, b = arb.shapes
        if a.collision_type != MARB:
            a, b = b, a
        d = (a.body.position - b.offset).normalized()
        v = a.body.velocity
        vn = v.dot(d)
        if vn < BUMP_KICK:
            a.body.velocity = v + d * (BUMP_KICK - vn)
            q = b.offset + d * b.radius
            events.append((now[0], "hit", a.tag, b.tag, q.x, q.y, 1.0))

    def jump(arb, space, data):                          # tremplin : renvoie la bille vers le haut
        a, b = arb.shapes
        if a.collision_type != MARB:
            a, b = b, a
        ax, ay, _, _, nx, ny, _ = c.pads[b.tag[1]]
        p, v = a.body.position, a.body.velocity
        if (p.x - ax) * nx + (p.y - ay) * ny <= 0:
            return
        vn = v.x * nx + v.y * ny
        if vn < PAD_KICK:
            a.body.velocity = (v.x + nx * (PAD_KICK - vn), v.y + ny * (PAD_KICK - vn))
            events.append((now[0], "hit", a.tag, b.tag, p.x - nx * R, p.y - ny * R, 1.0))

    sp.on_collision(MARB, None, post_solve=hit)
    sp.on_collision(MARB, BUMP, post_solve=hit, separate=bump)
    sp.on_collision(MARB, PAD, post_solve=hit, separate=jump)

    dt = 1 / STEP
    alive = list(range(N))
    passed, cur, last_sec = [], 0, len(c.lines) - 1
    t_open, t_final, winner = None, None, None
    opened, closed, outs, frames, ranks = [], [], [], [], []
    slow = {i: 0.0 for i in alive}
    nudges = 0
    step = 0
    while True:
        t = step * dt
        now[0] = t
        if t > max_time or (t_final is not None and t > t_final + END_HOLD + 0.6):
            break
        if step % (STEP // REC) == 0:                    # relevé : l'état exact à t = k / REC
            ranks.append(passed + sorted((i for i in alive if i not in passed), key=lambda i: -body[i].position.y)
                         + [o[1] for o in reversed(outs)])
            frames.append([(body[i].position.x if record else 0.0, body[i].position.y, body[i].angle if record else 0.0)
                           if i in alive else (math.nan, math.nan, 0.0) for i in range(N)])
        if t_open is not None and t >= t_open:
            sp.remove(gates[cur])
            events.append((t, "gate", cur, c.gates[cur]))
            opened.append(t)
            cur += 1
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
            if slow[i] > 1.2 and i not in passed and t_final is None and not any(
                    0 < h[0] - b.position.y < 60 for h in c.holes):
                b.velocity += (rng.uniform(-260, 260), -220)
                slow[i] = 0.0
                nudges += 1
        sp.step(dt)
        if t_open is None and t_final is None:
            line = c.lines[cur]
            for i in alive:
                if i not in passed and body[i].position.y > line:
                    passed.append(i)
                    if cur == last_sec:
                        t_final, winner = t, i
                        events.append((t, "win", i, body[i].position.x, line))
                        break
                    events.append((t, "pass", i, body[i].position.x, line, len(passed)))
            if t_final is None and cur < last_sec and len(passed) == len(alive) - 1:
                last = next(i for i in alive if i not in passed)
                p = body[last].position
                outs.append((t, last, line - p.y))
                events.append((t, "out", last, p.x, p.y, len(alive)))
                sp.remove(body[last], *body[last].shapes)
                alive.remove(last)
                closed.append(t)
                t_open = t + REOPEN
        step += 1
    pos = np.array(frames, np.float32)
    pos[:, :, :2] = np.round(pos[:, :, :2] * 16) / 16    # au 1/16 de pixel : invisible, et le fichier est plus léger
    pos[:, :, 2] = np.round(pos[:, :, 2] * 256) / 256
    return dict(seed=seed, version=COURSE_VERSION, t_final=t_final, winner=winner, outs=outs, opened=opened,
                closed=closed, nudges=nudges, start=grid, v0=v0, events=events if record else [], pos=pos,
                ranks=np.array(ranks, np.int8))


class Clock:
    """Temps vidéo <-> temps simulé (ralenti à l'arrivée)."""

    def __init__(self, tf):
        self.a, self.b = tf - SLOW_BEFORE, tf + SLOW_AFTER
        self.len = (self.b - self.a) / SLOW

    def to_sim(self, v):
        if v < self.a:
            return v
        if v < self.a + self.len:
            return self.a + (v - self.a) * SLOW
        return self.b + v - self.a - self.len

    def to_video(self, s):
        if s < self.a:
            return s
        if s < self.b:
            return self.a + (s - self.a) / SLOW
        return self.a + self.len + s - self.b


# ---------------------------------------------------------------- choix de la graine
def swaps(lead, hold):
    """nombre de changements de tête qui tiennent au moins `hold` relevés"""
    n, cur, run, cand = 0, lead[0], 0, lead[0]
    for x in lead:
        if x == cur:
            run, cand = 0, cur
        else:
            run = run + 1 if x == cand else 1
            cand = x
            if run >= hold:
                n, cur, run = n + 1, x, 0
    return n


def measure(s):
    """Ce qui fait une bonne course : le rythme demandé, des écarts serrés, des changements de tête.
    Le pays gagnant n'entre jamais dans le calcul."""
    if s["t_final"] is None:
        return None
    tf = s["t_final"]
    total = Clock(tf).to_video(tf + END_HOLD)
    marks = s["closed"] + [tf]
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    y = s["pos"][:, :, 1]
    k0, k1 = int(s["opened"][-1] * REC), int(tf * REC)
    duo = [i for i in range(N) if not np.isnan(y[k1, i])]
    final_gap = float(abs(y[k1, duo[0]] - y[k1, duo[1]]))
    final_swaps = swaps(list((y[k0:k1, duo[0]] > y[k0:k1, duo[1]]).astype(int)), REC // 5)
    lead_changes = swaps(list(s["ranks"][:k1, 0]), REC // 4)
    close = sum(max(0.0, 1 - o[2] / 300) for o in s["outs"])
    rhythm = sum(max(0.0, abs(g - 5.0) - 0.6) for g in gaps)
    ok = 35.0 <= total <= 40.0 and 4.0 <= marks[0] <= 5.0 and all(4.0 <= g <= 6.0 for g in gaps)
    score = 1.5 * close + 3.0 * max(0.0, 1 - final_gap / 350) + 0.25 * min(lead_changes, 14) + 0.9 * min(final_swaps, 3) \
        - 1.5 * s["nudges"] - 1.2 * rhythm
    return dict(seed=s["seed"], ok=ok, score=score, total=total, first=marks[0], gaps=[round(g, 2) for g in gaps],
                final_gap=round(final_gap), final_swaps=final_swaps, lead_changes=lead_changes, nudges=s["nudges"])


def _try(seed):
    return measure(simulate(seed))


def find_seed(start, tries, verbose=False):
    best = None
    with Pool() as pool:
        for m in pool.imap_unordered(_try, range(start, start + tries), chunksize=4):
            if m is None or not m["ok"]:
                continue
            if best is None or (m["score"], -m["seed"]) > (best["score"], -best["seed"]):
                best = m
                if verbose:
                    print("  meilleure pour l'instant :", m, flush=True)
    if best is None:
        sys.exit("Aucune course ne tient le rythme demandé : augmenter --tries ou changer --start.")
    return best


# ---------------------------------------------------------------- course enregistrée
def race_path(seed):
    return os.path.join(HERE, f"race_{seed}.npz")


def save_race(r):
    meta = {k: r[k] for k in ("seed", "version", "t_final", "winner", "outs", "opened", "closed", "nudges", "start", "v0", "events")}
    np.savez_compressed(race_path(r["seed"]), pos=r["pos"], ranks=r["ranks"], meta=np.array(json.dumps(meta)))


def load_race(seed):
    with np.load(race_path(seed)) as z:
        r = json.loads(str(z["meta"]))
        r["pos"], r["ranks"] = z["pos"], z["ranks"]
    r["events"] = [tuple(tuple(v) if isinstance(v, list) else v for v in e) for e in r["events"]]
    return r


def get_race(seed):
    """La course de cette graine : relue si elle est enregistrée, sinon simulée puis enregistrée."""
    if os.path.exists(race_path(seed)):
        r = load_race(seed)
        if r["version"] == COURSE_VERSION:
            return r, True
    r = simulate(seed, record=True)
    if r["t_final"] is None:
        sys.exit("Cette course ne se termine pas, essaie une autre graine.")
    save_race(r)
    return r, False


# ---------------------------------------------------------------- couleurs et petits outils
BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
WHITE = (255, 255, 255)
SOFT = (205, 200, 230)
GOLD = (255, 215, 90)
RED = (255, 55, 70)
GREEN = (110, 255, 150)
SCX, SCY = 490.0, 880.0              # point de l'écran visé par la caméra : le centre de la zone libre
Z0, ZMIN, ZMAX = 1.9, 0.6, 1.12      # zoom de la première image (gros plan), puis bornes pendant la course
WIN_H = 900.0                        # hauteur d'écran où doivent tenir la tête et la dernière (430 à 1330)
LOOP = 21                            # images de fondu entre la fin et le début
HUES = [0.52, 0.80, 0.36, 0.62, 0.92, 0.10, 0.50]    # une couleur néon par section
FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
G = {}
PLUS = skia.BlendMode.kPlus
STROKE = skia.Paint.kStroke_Style
ROUND = skia.Paint.kRound_Cap
FULL = skia.Rect.MakeLTRB(-1.1, -1.1, 1.1, 1.1)


def mix(a, b, q):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * q


def ease(k):
    k = min(1.0, max(0.0, k))
    return k * k * (3 - 2 * k)


def sec_col(k):
    return tuple(int(v * 255) for v in colorsys.hsv_to_rgb(HUES[k % len(HUES)], 0.62, 1.0))


def C(rgb, a=255):
    return skia.Color(int(min(255, max(0, rgb[0]))), int(min(255, max(0, rgb[1]))), int(min(255, max(0, rgb[2]))),
                      int(min(255, max(0, a))))


def P(rgb, a=255):
    return skia.Paint(AntiAlias=True, Color=C(rgb, a))


def poly(pts):
    p = skia.Path()
    p.moveTo(float(pts[0][0]), float(pts[0][1]))
    for q in pts[1:]:
        p.lineTo(float(q[0]), float(q[1]))
    p.close()
    return p


def star(cx, cy, r, rot=-90.0):
    """étoile à cinq branches, une pointe dans la direction `rot` (degrés)"""
    return poly([(cx + math.cos(math.radians(rot + 36 * j)) * (r if j % 2 == 0 else r * 0.382),
                  cy + math.sin(math.radians(rot + 36 * j)) * (r if j % 2 == 0 else r * 0.382)) for j in range(10)])


# ---------------------------------------------------------------- drapeaux
# Chaque drapeau se dessine dans un carré de -1 à 1 (la bille est le disque de rayon 1), aux couleurs officielles.
def bands_v(c, cols, cut=0.36):
    c.drawRect(FULL, P(cols[1]))
    c.drawRect(skia.Rect.MakeLTRB(-1.1, -1.1, -cut, 1.1), P(cols[0]))
    c.drawRect(skia.Rect.MakeLTRB(cut, -1.1, 1.1, 1.1), P(cols[2]))


def flag_france(c):
    bands_v(c, ((0, 85, 164), WHITE, (239, 65, 53)))


def flag_belgium(c):
    bands_v(c, ((14, 14, 18), (253, 218, 36), (239, 51, 64)))


def flag_italy(c):
    bands_v(c, ((0, 146, 70), (244, 245, 240), (206, 43, 55)))


def flag_morocco(c):                             # rouge, pentagramme vert au centre (rayon : 1/6 de la longueur)
    c.drawRect(FULL, P((193, 39, 45)))
    pts = [(0.5 * math.cos(math.radians(-90 + 144 * j)), 0.5 * math.sin(math.radians(-90 + 144 * j))) for j in range(5)]
    c.drawPath(poly(pts), skia.Paint(AntiAlias=True, Color=C((0, 98, 51)), Style=STROKE, StrokeWidth=0.08,
                                     StrokeJoin=skia.Paint.kMiter_Join))


def flag_algeria(c):                             # vert et blanc, croissant et étoile rouges (cotes de la loi)
    c.drawRect(FULL, P(WHITE))
    c.drawRect(skia.Rect.MakeLTRB(-1.1, -1.1, 0, 1.1), P((0, 102, 51)))
    inner = skia.Path()
    inner.addCircle(0.121, 0, 0.4)
    c.save()
    c.clipPath(inner, skia.ClipOp.kDifference, True)
    c.drawCircle(0, 0, 0.5, P((210, 16, 52)))
    c.restore()
    c.drawPath(star(0.202, 0, 0.25, 0.0), P((210, 16, 52)))


def flag_spain(c):                               # rouge, jaune, rouge, et les armoiries (simplifiées) côté hampe
    red, yellow = (170, 21, 27), (241, 191, 0)
    c.drawRect(FULL, P(yellow))
    c.drawRect(skia.Rect.MakeLTRB(-1.1, -1.1, 1.1, -0.5), P(red))
    c.drawRect(skia.Rect.MakeLTRB(-1.1, 0.5, 1.1, 1.1), P(red))
    x0 = -0.30
    for s in (-1, 1):                            # les deux colonnes
        c.drawRect(skia.Rect.MakeLTRB(x0 + s * 0.215 - 0.035, -0.17, x0 + s * 0.215 + 0.035, 0.24), P((215, 215, 222)))
        c.drawRect(skia.Rect.MakeLTRB(x0 + s * 0.215 - 0.055, 0.20, x0 + s * 0.215 + 0.055, 0.26), P((173, 133, 30)))
        c.drawRect(skia.Rect.MakeLTRB(x0 + s * 0.215 - 0.05, -0.22, x0 + s * 0.215 + 0.05, -0.16), P(red))
    shield = skia.Path()                         # l'écu : quatre quartiers, pointe arrondie
    shield.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0 - 0.145, -0.19, x0 + 0.145, 0.24), 0.02, 0.02))
    c.save()
    c.clipPath(shield, skia.ClipOp.kIntersect, True)
    c.drawRect(skia.Rect.MakeLTRB(x0 - 0.15, -0.2, x0, 0.02), P(red))
    c.drawRect(skia.Rect.MakeLTRB(x0, -0.2, x0 + 0.15, 0.02), P((236, 236, 236)))
    c.drawRect(skia.Rect.MakeLTRB(x0 - 0.15, 0.02, x0, 0.25), P((252, 196, 30)))
    for k in range(2):
        c.drawRect(skia.Rect.MakeLTRB(x0 - 0.115 + k * 0.06, 0.02, x0 - 0.085 + k * 0.06, 0.25), P(red))
    c.drawRect(skia.Rect.MakeLTRB(x0, 0.02, x0 + 0.15, 0.25), P(red))
    c.restore()
    c.drawOval(skia.Rect.MakeLTRB(x0 - 0.04, -0.03, x0 + 0.04, 0.07), P((0, 68, 173)))
    c.drawPath(shield, skia.Paint(AntiAlias=True, Color=C((120, 80, 10)), Style=STROKE, StrokeWidth=0.02))
    c.drawRect(skia.Rect.MakeLTRB(x0 - 0.12, -0.30, x0 + 0.12, -0.20), P((173, 133, 30)))    # la couronne
    c.drawRect(skia.Rect.MakeLTRB(x0 - 0.08, -0.27, x0 + 0.08, -0.22), P(red))


def flag_usa(c):                                 # 13 bandes, canton bleu, 50 étoiles (9 rangs de 6 et 5)
    c.drawRect(FULL, P(WHITE))
    for k in range(0, 13, 2):
        c.drawRect(skia.Rect.MakeLTRB(-1.1, -1 + k * 2 / 13, 1.1, -1 + (k + 1) * 2 / 13), P((178, 34, 52)))
    c.drawRect(skia.Rect.MakeLTRB(-1.1, -1.1, 0.14, -1 + 14 / 13), P((60, 59, 110)))
    if "usa" not in G:
        stars = skia.Path()
        for row in range(9):
            for k in range(6 - row % 2):
                stars.addPath(star(-0.89 + (2 * k + row % 2) * 0.089, -0.90 + row * 0.106, 0.042))
        G["usa"] = stars
    c.drawPath(G["usa"], P(WHITE))


def flag_brazil(c):                              # vert, losange jaune, globe bleu, bande blanche, étoiles
    c.drawRect(FULL, P((0, 156, 59)))
    c.drawPath(poly([(-0.86, 0), (0, -0.66), (0.86, 0), (0, 0.66)]), P((255, 223, 0)))
    globe = skia.Path()
    globe.addCircle(0, 0, 0.37)
    c.drawPath(globe, P((0, 39, 118)))
    c.save()
    c.clipPath(globe, skia.ClipOp.kIntersect, True)
    c.drawCircle(-0.25, 0.80, 0.86, skia.Paint(AntiAlias=True, Color=C(WHITE), Style=STROKE, StrokeWidth=0.075))
    c.restore()
    for x, y, r in ((-0.22, 0.12, 0.03), (-0.10, 0.21, 0.025), (0.03, 0.14, 0.03), (0.11, 0.26, 0.025), (-0.03, 0.29, 0.03),
                    (0.20, 0.22, 0.022), (-0.20, 0.25, 0.022), (0.13, -0.15, 0.03)):
        c.drawCircle(x, y, r, P(WHITE))


# col : couleur néon de la bille (traînée, halo, nom) ; shards : couleurs des éclats quand elle est éliminée
FLAGS = {
    "FRANCE":  dict(code="FRA", col=(90, 150, 255), draw=flag_france, shards=((0, 85, 164), WHITE, (239, 65, 53))),
    "BELGIUM": dict(code="BEL", col=(255, 214, 50), draw=flag_belgium, shards=((60, 60, 70), (253, 218, 36), (239, 51, 64))),
    "MOROCCO": dict(code="MAR", col=(255, 70, 80), draw=flag_morocco, shards=((193, 39, 45), (230, 60, 60), (0, 150, 80))),
    "ALGERIA": dict(code="ALG", col=(60, 230, 140), draw=flag_algeria, shards=((0, 140, 70), WHITE, (210, 16, 52))),
    "ITALY":   dict(code="ITA", col=(190, 255, 205), draw=flag_italy, shards=((0, 146, 70), WHITE, (206, 43, 55))),
    "SPAIN":   dict(code="ESP", col=(255, 150, 40), draw=flag_spain, shards=((200, 30, 36), (241, 191, 0), (241, 191, 0))),
    "USA":     dict(code="USA", col=(235, 238, 255), draw=flag_usa, shards=((178, 34, 52), WHITE, (80, 80, 160))),
    "BRAZIL":  dict(code="BRA", col=(190, 255, 60), draw=flag_brazil, shards=((0, 156, 59), (255, 223, 0), (30, 70, 170))),
}


def flag_of(i):
    return FLAGS[COUNTRIES[i]]


# ---------------------------------------------------------------- la course, image par image
class Show:
    """La course enregistrée, puis tout ce qui en découle pour l'image et le son : caméra, classement,
    noms, étincelles. Chaque image se dessine ensuite seule, sans les précédentes."""

    def __init__(self, race):
        r = self.race = race
        self.c = Course(r["seed"])
        self.pos = np.asarray(r["pos"], float)
        self.ranks = np.asarray(r["ranks"])
        self.start, self.v0 = np.array(r["start"], float), np.array(r["v0"], float)
        self.tf, self.win = float(r["t_final"]), int(r["winner"])
        self.clock = Clock(self.tf)
        self.nf = int(round(self.clock.to_video(self.tf + END_HOLD) * FPS))
        self.D = self.nf / FPS
        self.events = r["events"]
        self.opened, self.closed, self.outs = list(r["opened"]), list(r["closed"]), [tuple(o) for o in r["outs"]]
        self.out_t = {int(o[1]): float(o[0]) for o in self.outs}
        self.duo = [i for i in range(N) if i not in self.out_t]          # les deux finalistes, dans l'ordre de la liste
        self.cols = [sec_col(k) for k in range(len(SECTIONS))]
        self._plan()
        self._effects()

    def sample(self, t):
        """positions et angles à l'instant t (NaN pour une bille éliminée) ; avant 0, la chute qui mène à la première image"""
        if t < 0:
            return (self.start[:, 0] + self.v0[:, 0] * t, self.start[:, 1] + self.v0[:, 1] * t + 0.5 * GRAVITY * t * t,
                    np.zeros(N))
        f = min(t * REC, len(self.pos) - 1.001)
        k = int(f)
        a, b = self.pos[k], self.pos[k + 1]
        p = a + (np.where(np.isnan(b), a, b) - a) * (f - k)
        return p[:, 0], p[:, 1], p[:, 2]

    def _plan(self):
        nf, c, last_sec = self.nf, self.c, len(SECTIONS) - 1
        self.cam, self.slots, self.lab = np.zeros((nf, 3)), np.zeros((nf, N)), np.zeros((nf, N))
        self.last = np.full(nf, -1)
        passes = [(e[0], e[2]) for e in self.events if e[1] == "pass"]
        cx, cy, z = MID, START_Y + (SCY - 800) / Z0, Z0              # première image : le groupe en gros plan
        vx = vy = vz = 0.0
        slots, lab = np.argsort(self.ranks[0]).astype(float), np.zeros(N)
        for f in range(nf):
            t = self.clock.to_sim(f / FPS)
            x, y, _ = self.sample(t)
            on = ~np.isnan(y)
            k = min(bisect_right(self.opened, t), last_sec)
            # --- caméra : la tête et la dernière tiennent dans la zone libre ; sinon on garde la tête
            if t >= self.tf:
                cxt, cyt, zt = MID, c.finish + 150, 1.0
            else:
                lead = min(float(y[on].max()), c.lines[k] + (150 if k < last_sec else 60))
                tail = min(float(y[on].min()), lead)
                need = lead - tail + 2 * R + 130
                zt = min(ZMAX, WIN_H / need)
                if zt > 1:
                    zt = max(1.0, min(zt, 860 / (float(x[on].max() - x[on].min()) + 2 * R + 60)))
                zt = max(zt, ZMIN)
                cyt = (lead + tail) / 2 if need * zt <= WIN_H + 1 else lead + R + 65 - WIN_H / zt / 2
                lim = 450 - 450 / zt if zt > 1 else 0.0
                cxt = float(np.clip((x[on].max() + x[on].min()) / 2, MID - lim, MID + lim))
            if f:                                # ressorts amortis : aucun à-coup
                vy += (17.6 * (cyt - cy) - 8.4 * vy) / FPS
                cy += vy / FPS
                vx += (17.6 * (cxt - cx) - 8.4 * vx) / FPS
                cx += vx / FPS
                vz += (25.0 * (math.log(zt) - math.log(z)) - 10.0 * vz) / FPS
                z = math.exp(math.log(z) + vz / FPS)
            self.cam[f] = cx, cy, z
            # --- classement en direct : chaque pastille glisse vers sa place
            target = np.argsort(self.ranks[min(int(t * REC), len(self.ranks) - 1)])
            slots = target.astype(float) if f == 0 else slots + (target - slots) * 0.16
            self.slots[f] = slots
            # --- noms : affichés quand rien ne passe devant, avec un fondu
            sx, sy, rr = SCX + (x - cx) * z, SCY + (y - cy) * z, R * z
            for i in range(N):
                tgt = 0.0
                if on[i] and t < self.tf and sy[i] - rr - 26 > 425 and sy[i] < H - 330:
                    tgt = 1.0
                    for j in range(N):
                        if j != i and on[j] and abs(sx[j] - sx[i]) < rr + 78 and -(rr + 64) < sy[j] - sy[i] < 14:
                            tgt = 0.0
                            break
                lab[i] = tgt if f == 0 else lab[i] + (tgt - lab[i]) * 0.4
            self.lab[f] = lab
            # --- la dernière des billes encore en course : c'est elle qui risque l'élimination
            if k < last_sec and t > 1.5 and (k >= len(self.closed) or t < self.closed[k]):
                t0 = self.opened[k - 1] if k else 0.0
                safe = {i for tp, i in passes if t0 <= tp <= t}
                cand = [i for i in range(N) if on[i] and i not in safe]
                if len(cand) >= 2:
                    self.last[f] = min(cand, key=lambda i: y[i])

    def _effects(self):
        nf, c, tv = self.nf, self.c, self.clock.to_video
        rng = np.random.default_rng(2026)
        acc, kicks, lit = [], [], {}
        self.rings = []

        def emit(t, x, y, n, cols, vmin, vmax, life, size, kind, white=0.3, drag=3.0, spread=6.0, grav=0.0):
            a, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(vmin, vmax, n)
            pal = np.asarray(cols, float).reshape(-1, 3)
            rgb = pal[rng.integers(0, len(pal), n)]
            rgb = rgb + (255 - rgb) * (rng.random(n) * white)[:, None]
            acc.append((np.full(n, t), x + rng.uniform(-spread, spread, n), y + rng.uniform(-spread, spread, n),
                        np.cos(a) * v, np.sin(a) * v, rng.uniform(*life, n), rng.uniform(*size, n), np.full(n, kind), rgb,
                        np.full(n, drag), np.full(n, grav)))

        for e in self.events:
            t, kind = e[0], e[1]
            if kind == "hit":
                _, _, i, tag, x, y, J = e
                col = flag_of(i)["col"]
                if isinstance(tag, tuple):
                    lit.setdefault(tag, []).append((t, i, J))
                    if tag[0] in "bj":           # bumper ou tremplin : gerbe à la couleur de la section
                        sec = c.bumpers[tag[1]][3] if tag[0] == "b" else c.pads[tag[1]][6]
                        emit(t, x, y, 10, [self.cols[sec], col], 150, 600, (0.2, 0.5), (3, 5), 0, white=0.5)
                        kicks.append((tv(t), 3.0, 0.0))
                    elif J > 0.4:
                        emit(t, x, y, 4, [col], 120, 420, (0.2, 0.4), (2.5, 4.5), 0, white=0.5)
                elif J > 0.3:                    # bille contre bille, ou contre un mur
                    emit(t, x, y, 4, [col, WHITE], 120, 420, (0.2, 0.4), (2.5, 4.5), 0, white=0.6)
            elif kind == "pass":
                self.rings.append((t, e[3], e[4], flag_of(e[2])["col"], R, R + 75, 0.32, 6))
            elif kind == "out":
                _, _, i, x, y, _ = e
                f = flag_of(i)
                emit(t, x, y, 120, f["shards"], 150, 1150, (0.7, 1.5), (5, 12), 1, white=0.25, drag=2.4, spread=26, grav=520)
                emit(t, x, y, 70, [WHITE, f["col"]], 250, 1300, (0.4, 0.9), (3, 6), 0, white=0.6, spread=20)
                self.rings.append((t, x, y, WHITE, 40, 560, 0.6, 13))
                self.rings.append((t, x, y, f["col"], 40, 360, 0.5, 9))
                kicks.append((tv(t), 16.0, 0.30))
            elif kind == "gate":
                kicks.append((tv(t), 3.0, 0.0))
            elif kind == "win":
                _, _, i, x, y = e
                emit(t, x, y, 150, [GOLD, WHITE, flag_of(i)["col"]], 200, 1400, (0.5, 1.2), (3, 7), 0, white=0.5, spread=20)
                self.rings.append((t, x, y, WHITE, 40, 800, 0.25, 14))
                kicks.append((tv(t), 22.0, 0.55))
        self.lit = {tag: (np.array([h[0] for h in v]), [h[1] for h in v], [h[2] for h in v]) for tag, v in lit.items()}
        cat = [np.concatenate([a[j] for a in acc]) for j in range(11)]
        (self.p_t, self.p_x, self.p_y, self.p_vx, self.p_vy, self.p_life, self.p_size, self.p_kind, self.p_rgb, self.p_drag,
         self.p_grav) = cat
        self.p_rot, self.p_rotv = rng.uniform(0, np.pi, len(self.p_t)), rng.uniform(-14, 14, len(self.p_t))
        # tremblement et éclair, image par image
        tt = np.arange(nf) / FPS
        self.shake, self.flash = np.zeros(nf), np.zeros(nf)
        for t0, s, fl in kicks:
            d = tt - t0
            on = d >= 0
            self.shake = np.maximum(self.shake, np.where(on, s * np.exp(-9 * np.maximum(d, 0)), 0))
            if fl:
                self.flash = np.maximum(self.flash, np.where(on, fl * np.exp(-7 * np.maximum(d, 0)), 0))
        self.noise = rng.uniform(-1, 1, (nf, 2))
        # confettis de la victoire (à l'écran) : direction, vitesse, couleur, taille
        m = 3 * 150
        pal = np.array(list(flag_of(self.win)["shards"]) + [GOLD, WHITE], float)
        a, v = rng.uniform(0, 2 * np.pi, m), rng.uniform(250, 1500, m)
        self.conf = dict(vx=np.cos(a) * v, vy=np.sin(a) * v - 350, rgb=pal[rng.integers(0, len(pal), m)],
                         size=rng.uniform(7, 15, m), life=rng.uniform(1.4, 2.6, m), rot=rng.uniform(0, np.pi, m),
                         rotv=rng.uniform(-12, 12, m))

    def lit_at(self, tag, t):
        """dernier choc reçu par un obstacle : (âge, bille, force)"""
        h = self.lit.get(tag)
        if h is None:
            return 9.0, 0, 0.0
        k = int(np.searchsorted(h[0], t, "right")) - 1
        return (t - h[0][k], h[1][k], h[2][k]) if k >= 0 else (9.0, 0, 0.0)

    def describe(self):
        tv = self.clock.to_video
        out = [f"Graine {self.race['seed']} : {self.D:.2f} s, {self.nf} images"]
        for k, (t, i, gap) in enumerate(self.outs):
            out.append(f"  {tv(t):5.2f} s  élimination {k + 1} : {COUNTRIES[int(i)]}, à {gap:.0f} px de la ligne")
        out.append(f"  {tv(self.opened[-1]):5.2f} s  finale : {COUNTRIES[self.duo[0]]} contre {COUNTRIES[self.duo[1]]}")
        out.append(f"  {tv(self.tf):5.2f} s  arrivée : {COUNTRIES[self.win]} gagne")
        return "\n".join(out)


# ---------------------------------------------------------------- audio
def pluck(freq, dur=0.7, dec=6.0, bright=1.0):
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for m, amp, d in ((1, 1.0, 1), (2, 0.35 * bright, 1.6), (3.01, 0.16 * bright, 2.4), (5.4, 0.06 * bright, 5)):
        if freq * m < 15000:
            out += amp * np.sin(2 * np.pi * freq * m * t) * np.exp(-t * dec * d)
    return out * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.02)


def glass(freq, dur=0.45, dec=16.0, seed=0):
    """tintement de verre : partiels inharmoniques et petit choc sec"""
    rng = np.random.default_rng(100 + seed)
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for m, amp, d in ((1, 1.0, 1), (2.32, 0.6, 1.5), (3.86, 0.42, 2.1), (5.47, 0.28, 2.9), (7.63, 0.14, 4)):
        fq = freq * m * (1 + rng.uniform(-0.01, 0.01))
        if fq < 16000:
            out += amp * np.sin(2 * np.pi * fq * t + rng.uniform(0, 6.28)) * np.exp(-t * dec * d)
    click = rng.standard_normal(len(t)) * np.exp(-t * 900) * 0.6
    return (out + click) * np.minimum(1, t / 0.0006) * np.minimum(1, (dur - t) / 0.01)


def sweep(f0, f1, dur, dec, rate=26.0, drive=1.0):
    """coup grave : sinus dont la hauteur glisse de f0 à f1"""
    t = np.arange(int(SR * dur)) / SR
    f = f1 + (f0 - f1) * np.exp(-t * rate)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * dec)
    if drive > 1:
        x = np.tanh(x * drive) / math.tanh(drive)
    return x * np.minimum(1, t / 0.001) * np.minimum(1, (dur - t) / 0.03)


def band(x, lo, hi):
    sp, fr = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(sp / (1 + (lo / np.maximum(fr, 0.05)) ** 4) / (1 + (fr / hi) ** 4), len(x))


def noise(dur, dec, lo, hi, seed, attack=0.001):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = band(np.random.default_rng(seed).standard_normal(n), lo, hi)
    return x / np.abs(x).max() * np.exp(-t * dec) * np.minimum(1, t / attack) * np.minimum(1, (dur - t) / 0.01)


def swell(dur, f0, f1, seed):
    """montée : souffle et sifflement qui grimpent, pour amener un temps fort"""
    m = int(SR * dur)
    q = np.arange(m) / m
    x = band(np.random.default_rng(seed).standard_normal(m), 600, 9000)
    return (x / np.abs(x).max() * 0.6 * q ** 2.5 + np.sin(2 * np.pi * np.cumsum(f0 + (f1 - f0) * q ** 2) / SR) * q ** 2) \
        * np.minimum(1, (1 - q) * m / (0.004 * SR))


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


PROG = [(0, 3, 7), (-4, 0, 3), (3, 7, 10), (-2, 2, 5)]      # un accord par section : sol mineur, mi bémol, si bémol, fa
END_CHORD = (0, 4, 7)                                       # sol majeur pour la victoire
KEY = 98.0
CEIL = 10 ** (-2 / 20)                                      # plafond du limiteur : -2 dB


def build_audio(sh):
    """renvoie (son stéréo de la durée exacte de la vidéo, mesures de contrôle)"""
    n = sh.nf * SR // FPS
    Lc, Rc, low = np.zeros(n), np.zeros(n), np.zeros(n)
    rng = np.random.default_rng(88)
    tv = sh.clock.to_video
    cross, slow0, D = tv(sh.tf), sh.tf - SLOW_BEFORE, sh.D   # passage de la ligne, début du ralenti, fin
    bounds = [0.0] + [tv(t) for t in sh.opened] + [slow0]    # les sections, en temps vidéo

    def put(buf, sig, t, g=1.0):
        i = int(round(t * SR))
        if i < 0:
            sig, i = sig[-i:], 0
        m = min(len(sig), n - i)
        if m > 0:
            buf[i:i + m] += sig[:m] * g

    def pan(sig, t, g=1.0, x=None):
        p = 0.0 if x is None else float(np.clip((x - MID) / 450, -1, 1)) * 0.5
        put(Lc, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        put(Rc, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    bank = {}

    def snd(kind, sm):
        """un son accordé sur le demi-ton sm : verre (billes), bois (plots), note (musique)"""
        if (kind, sm) not in bank:
            if kind == "tink":
                bank[kind, sm] = glass(KEY * 8 * 2 ** (sm / 12), 0.42, 17, sm)
            elif kind == "peg":
                bank[kind, sm] = pluck(KEY * 4 * 2 ** (sm / 12), 0.3, 15, 0.7)
            elif kind == "note":
                bank[kind, sm] = pluck(KEY * 2 ** (sm / 12), 0.3, 11.0)
            else:
                bank[kind, sm] = pluck(KEY * 4 * 2 ** (sm / 12), 0.2, 16.0)
        return bank[kind, sm]

    def tone(ch, k):
        return ch[k % 3] + 12 * ((k // 3) % 2)

    def chord(t):
        return PROG[min(max(bisect_right(bounds, t) - 1, 0), len(bounds) - 2) % 4]

    thud = sweep(150, 50, 0.22, 16, 30)
    kick = sweep(120, 46, 0.16, 22, 34)
    hat = noise(0.04, 120, 6000, 14000, 3)
    tock = noise(0.05, 90, 500, 4000, 5)
    wood = pluck(196, 0.16, 30, 0.4) + noise(0.16, 110, 800, 5000, 6) * 0.5
    crack = glass(830, 0.4, 20, 40) + noise(0.4, 55, 1500, 9000, 4)[:int(SR * 0.4)] * 0.8
    tb = np.arange(int(SR * 0.3)) / SR                       # tremplin : « boing » qui monte
    boing = np.sin(2 * np.pi * np.cumsum(170 + 420 * (tb / 0.3) ** 0.6) / SR) * np.exp(-tb * 9) * np.minimum(1, tb / 0.002)

    # --- musique : nappe et ostinato, un accord par section, le tempo monte un peu à chaque élimination
    for j in range(len(bounds) - 1):
        t0, t1, ch = bounds[j], bounds[j + 1], PROG[j % 4]
        m = int((t1 - t0) * SR)
        tt = np.arange(m) / SR
        env = np.minimum(1, tt / 0.08) * np.minimum(1, (t1 - t0 - tt) / 0.08)
        pad = sum(0.6 * np.sin(2 * np.pi * KEY * 2 ** (sm / 12) * tt)
                  + np.sin(2 * np.pi * 2 * KEY * 2 ** (sm / 12) * tt + 0.3 * np.sin(2 * np.pi * 0.7 * tt)) for sm in ch)
        for buf in (Lc, Rc):
            put(buf, pad * env, t0, 0.012 + 0.005 * j)
        step, k = 0.32 - 0.013 * j, 0
        fin = 1.3 if j == len(bounds) - 2 else 1.0           # la finale : deux billes seulement, la musique porte
        while t0 + k * step < t1 - 0.05:
            ts = t0 + k * step
            sm = (ch[0], ch[0], ch[2], ch[0], ch[1], ch[0], ch[2], ch[0] + 12)[k % 8]
            put(low, snd("note", sm), ts, (0.15 + 0.030 * j) * fin)
            pan(snd("high", sm), ts, (0.05 + 0.016 * j) * fin)
            if k % 2 == 0:
                put(low, kick, ts, (0.15 + 0.040 * j) * fin)
            if j >= 2 and k % 2 == 1:
                pan(hat, ts, 0.03 + 0.008 * j)
            k += 1

    # --- première image : un coup grave, un souffle et un accord, puis les billes s'entrechoquent
    put(low, sweep(180, 45, 0.5, 8, 20, 2.0), 0.0, 0.62)
    pan(noise(0.6, 6, 300, 5000, 18, attack=0.004), 0.0, 0.22)
    for j, sm in enumerate((12, 19, 24)):
        pan(pluck(KEY * 2 * 2 ** (sm / 12), 0.9, 4.5, 1.3), j * 0.008, 0.13)

    # --- tout ce que la course déclenche, à l'image près
    last = {}
    for e in sh.events:
        t, kind = tv(e[0]), e[1]
        if kind == "hit":
            _, _, i, tag, x, _, J = e
            if t - last.get(i, -1) < 0.06:
                continue
            last[i] = t
            ch = chord(t) if t < cross else END_CHORD
            if isinstance(tag, tuple):
                if tag[0] == "b":                # bumper : verre et coup sourd
                    pan(snd("tink", tone(ch, i)), t, 0.24, x)
                    put(low, thud, t, 0.30)
                elif tag[0] == "j":              # tremplin
                    pan(boing, t, 0.22, x)
                    pan(snd("tink", tone(ch, i) + 12), t, 0.14, x)
                    put(low, thud, t, 0.22)
                elif tag[0] == "p":              # plot : bois accordé
                    pan(snd("peg", tone(ch, i + tag[1])), t, 0.06 + 0.13 * J, x)
                elif tag[0] == "s":              # moulin
                    pan(wood, t, 0.07 + 0.13 * J, x)
                else:                            # plaque mobile
                    pan(tock, t, 0.04 + 0.08 * J, x)
            elif tag is None:                    # mur, pente, porte
                pan(tock, t, 0.03 + 0.07 * J, x)
            else:                                # bille contre bille : verre
                pan(snd("tink", tone(ch, i + tag) + 12), t, 0.08 + 0.20 * J, x)
        elif kind == "pass":                     # une bille passe la ligne : note qui monte à chaque passage
            pan(snd("peg", tone(chord(t), e[5] - 1) + 12), t, 0.11, e[3])
        elif kind == "out":                      # élimination : le verre éclate
            x = e[3]
            pan(crack, t, 0.45, x)
            put(low, sweep(130, 32, 1.4, 2.6, 10, 2.2), t, 0.62)
            pan(noise(1.0, 5, 1500, 14000, 15), t, 0.27, x)
            for j in range(16):
                pan(snd("tink", int(rng.integers(0, 14))), t + float(rng.exponential(0.09)), float(rng.uniform(0.07, 0.18)),
                    x + float(rng.uniform(-200, 200)))
        elif kind == "gate":                     # la porte s'ouvre : nouvel accord
            final = e[2] == len(sh.opened) - 1
            ch = chord(t + 0.01)
            pan(noise(0.25, 14, 800, 7000, 21), t, 0.11)
            put(low, sweep(180, 50, 0.3, 12), t, 0.50 if final else 0.28)
            for j, sm in enumerate((ch[0] + 12, ch[2] + 12, ch[0] + 24)):
                pan(pluck(KEY * 2 * 2 ** (sm / 12), 0.9, 4.5, 1.3), t + j * 0.01, 0.17 if final else 0.11)
            if final:                            # montée juste avant la finale
                sw = swell(REOPEN, 250, 1300, 31)
                put(Lc, sw, t - REOPEN, 0.07)
                put(Rc, sw, t - REOPEN, 0.07)

    # --- arrivée : montée pendant le ralenti, grand coup au passage de la ligne, accord majeur
    sw = swell(cross - slow0, 110, 620, 32)
    put(Lc, sw, slow0, 0.17)
    put(Rc, sw, slow0, 0.17)
    put(low, sweep(170, 36, 1.8, 2.2, 14, 2.5), cross, 0.70)
    pan(noise(1.6, 2.8, 1500, 15000, 11), cross, 0.30)
    pan(glass(1568, 0.8, 7, 60), cross, 0.30)
    for j, sm in enumerate((0, 7, 12, 16, 19, 24, 28)):
        pan(pluck(2 * KEY * 2 ** (sm / 12), 2.4, 1.8, 1.6), cross + WIN_DELAY + j * 0.05, 0.14)
    t0 = cross + WIN_DELAY + 0.35
    m = n - int(t0 * SR)
    tt = np.arange(m) / SR
    pad = sum(0.6 * np.sin(2 * np.pi * KEY * 2 ** (sm / 12) * tt)
              + np.sin(2 * np.pi * 2 * KEY * 2 ** (sm / 12) * tt + 0.3 * np.sin(2 * np.pi * 0.7 * tt)) for sm in END_CHORD)
    for buf in (Lc, Rc):
        put(buf, pad * np.minimum(1, tt / 0.3), t0, 0.030)
    k, ec = 0, END_CHORD
    while t0 + k * 0.24 < D - 0.05:
        ts = t0 + k * 0.24
        sm = (ec[0], ec[2], ec[1], ec[2], ec[0] + 12, ec[2], ec[1], ec[2])[k % 8]
        put(low, snd("note", sm), ts, 0.24)
        pan(snd("high", sm), ts, 0.10)
        if k % 2 == 0:
            put(low, kick, ts, 0.27)
        else:
            pan(hat, ts, 0.045)
        k += 1
    # --- boucle : une montée sur la dernière demi-seconde, qui retombe sur le coup de la première image
    sw = swell(0.5, 300, 1500, 33)
    put(Lc, sw, D - 0.5, 0.22)
    put(Rc, sw, D - 0.5, 0.22)

    low = np.tanh(low)                            # les gros coups graves sont arrondis, jamais écrêtés
    ir_len = int(SR * 1.2)
    m, tt = n + ir_len, np.arange(ir_len) / SR
    chans = []
    for buf, s1 in ((Lc, 7), (Rc, 8)):            # réverbération légère, les graves restent secs
        ir = np.zeros(m)
        ir[:ir_len] = np.random.default_rng(s1).standard_normal(ir_len) * np.exp(-tt * 6) * 0.02
        ir[0] = 1.0
        chans.append(np.fft.irfft(np.fft.rfft(buf, m) * np.fft.rfft(ir), m)[:n] + low)
    st = np.stack(chans, 1)
    st *= np.minimum(1, (n - np.arange(n)) / (0.004 * SR))[:, None]   # 4 ms : seulement contre le clic à la boucle
    thr = float(np.abs(st).max()) * 10 ** (-6 / 20)   # au plus 6 dB de réduction, sur les plus gros coups seulement
    st, gmin, active = limiter(st, thr)
    st *= CEIL / thr                              # crête à -2 dB : aucune saturation

    def rms(a, b):
        return 20 * math.log10(math.sqrt(float(np.mean(st[int(a * SR):int(b * SR)] ** 2))) + 1e-12)

    marks = bounds[:-1] + [cross]
    info = {"peak": float(np.abs(st).max()), "clipped": int((np.abs(st) >= 0.999).sum()),
            "limit_db": 20 * math.log10(gmin), "limit_active": active, "rms": rms(0, D), "first_second": rms(0, 1),
            "sections": [rms(marks[j], marks[j + 1]) for j in range(len(marks) - 1)],
            "win": rms(cross, min(D, cross + 1.5)), "last": rms(D - 0.5, D)}
    return st, info


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.round(st * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- rendu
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


def text_path(s, size):
    key = ("path", s, round(size, 2))
    if key not in G:                             # le texte devient un tracé : mêmes contours sur tous les systèmes
        f = font(size)
        glyphs = f.textToGlyphs(s)
        path, px = skia.Path(), 0.0
        for gid, adv in zip(glyphs, f.getWidths(glyphs)):
            gp = f.getPath(gid)
            if gp is not None:
                path.addPath(gp, px, 0)
            px += adv
        G[key] = (path, px, f.getMetrics().fCapHeight)
    return G[key]


def text(c, s, x, y, size, col=WHITE, outline=7, scale=1.0, alpha=1.0, fit=None):
    """texte à contour noir, centré sur (x, y) ; fit : largeur à ne pas dépasser"""
    if alpha <= 0.003:
        return
    path, w, cap = text_path(s, size)
    if fit:
        scale = min(scale, fit / w)
    c.save()
    c.translate(x, y)
    c.scale(scale, scale)
    c.translate(-w / 2, cap / 2)
    c.drawPath(path, skia.Paint(AntiAlias=True, Color=C((0, 0, 0), 255 * alpha), Style=STROKE,
                                StrokeWidth=outline * 2, StrokeJoin=skia.Paint.kRound_Join))
    c.drawPath(path, P(col, 255 * alpha))
    c.restore()


def init(seed):
    race, _ = get_race(seed)
    G.clear()
    G["face"] = load_face()
    G["sh"] = Show(race)
    # fond : dégradé presque noir, un peu plus sombre sur les bords
    ys, xs = np.mgrid[0:H, 0:W]
    q = (ys / H)[:, :, None]
    bg = np.array(BG_TOP)[None, None, :] * (1 - q) + np.array(BG_BOT)[None, None, :] * q
    r2 = ((xs - SCX) / (W * 0.75)) ** 2 + ((ys - H / 2) / (H * 0.75)) ** 2
    bg = bg * (1 - 0.45 * np.clip(r2, 0, 1))[:, :, None]
    G["bg"] = np.concatenate([np.round(bg[:, :, ::-1]), np.full((H, W, 1), 255.0)], 2).astype(np.uint8)
    qy, qx = np.mgrid[0:H // 4, 0:W // 4] * 4 + 2
    G["amb"] = np.exp(-(((qx - SCX) / 560) ** 2 + ((qy - SCY) / 760) ** 2))[:, :, None]
    G["scene"] = np.zeros((H, W, 4), np.uint8)
    G["out"] = np.zeros((H, W, 4), np.uint8)
    # l'ordre des octets (B, V, R, A) est imposé : l'ordre par défaut de skia dépend du système
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    # flou du halo : deux gaussiennes (serrée et large) appliquées dans le domaine de Fourier
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.55 * np.exp(-2 * np.pi ** 2 * 2.4 ** 2 * f2) + 0.38 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]
    # bandeau sombre en haut : le titre et le classement restent lisibles quand le parcours passe derrière
    G["band"] = skia.Paint()
    G["band"].setShader(skia.GradientShader.MakeLinear([(0, 0), (0, 455)], [C((4, 3, 12), 238), C((4, 3, 12), 238), C((4, 3, 12), 0)],
                                                       [0.0, 0.87, 1.0]))


def glow_dot(c, x, y, r, col, alpha, col2=None):
    p = skia.Paint(AntiAlias=True, BlendMode=PLUS)
    p.setShader(skia.GradientShader.MakeRadial((x, y), r, [C(col, alpha), C(col if col2 is None else col2, 0)]))
    c.drawCircle(x, y, r, p)


def neon_line(c, ax, ay, bx, by, r, col, lit=0.0):
    """barre néon : bord coloré, cœur presque blanc (le halo vient ensuite)"""
    col = mix(col, WHITE, lit)
    p = skia.Paint(AntiAlias=True, Color=C(col), Style=STROKE, StrokeWidth=2 * r, StrokeCap=ROUND)
    c.drawLine(ax, ay, bx, by, p)
    p.setColor(C(mix(col, WHITE, 0.75)))
    p.setStrokeWidth(0.8 * r)
    c.drawLine(ax, ay, bx, by, p)


def draw_marble(c, i, x, y, r, ang=0.0, dead=False):
    """Bille de verre : le drapeau exact à l'intérieur, puis le volume, le bord et les reflets. Ni œil ni visage."""
    f = flag_of(i)
    c.save()
    c.translate(x, y)
    c.drawCircle(0, 0, r + 1.5, skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 150), Style=STROKE, StrokeWidth=3))
    clip = skia.Path()
    clip.addCircle(0, 0, r)
    c.save()
    c.clipPath(clip, skia.ClipOp.kIntersect, True)
    c.save()                                     # le drapeau se balance sans se retourner : il reste lisible
    c.rotate(math.degrees(0.38 * math.sin(ang)))
    c.scale(r, r)
    f["draw"](c)
    c.restore()
    edge = skia.Paint(AntiAlias=True)            # le bord de la sphère s'assombrit : volume du verre
    edge.setShader(skia.GradientShader.MakeRadial((0, 0), r, [C((0, 0, 0), 0), C((0, 0, 0), 0), C((0, 0, 14), 170)], [0.0, 0.58, 1.0]))
    c.drawCircle(0, 0, r, edge)
    glow_dot(c, r * 0.22, r * 0.50, r * 0.75, WHITE, 62)              # la lumière ressort en bas, à travers le verre
    sheen = skia.Paint(AntiAlias=True)
    sheen.setShader(skia.GradientShader.MakeRadial((-r * 0.30, -r * 0.50), r * 0.95, [C(WHITE, 70), C(WHITE, 0)]))
    c.drawCircle(0, 0, r, sheen)
    if dead:
        c.drawCircle(0, 0, r, P((4, 3, 12), 185))
    c.restore()
    rim = skia.Paint(AntiAlias=True, Style=STROKE, StrokeWidth=max(2.0, r * 0.055))
    rim.setShader(skia.GradientShader.MakeLinear([(-r, -r), (r, r)], [C((255, 252, 244), 90 if dead else 255),
                                                                         C(f["col"], 60 if dead else 170),
                                                                         C(mix(f["col"], WHITE, 0.6), 80 if dead else 235)]))
    c.drawCircle(0, 0, r - 1.5, rim)
    if not dead:
        c.save()                                 # reflet principal, en haut à gauche
        c.rotate(-38)
        hl = P(WHITE, 220)
        hl.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, r * 0.045))
        c.drawOval(skia.Rect.MakeLTRB(-r * 0.30, -r * 0.82, r * 0.30, -r * 0.54), hl)
        c.restore()
        c.drawArc(skia.Rect.MakeLTRB(-r * 0.8, -r * 0.8, r * 0.8, r * 0.8), 15, 50, False,
                  skia.Paint(AntiAlias=True, Color=C(WHITE, 95), Style=STROKE, StrokeWidth=r * 0.07, StrokeCap=ROUND))
    c.restore()


def draw_course(c, sh, t, v, cur, y0, y1, z):
    """le parcours néon, en coordonnées du monde ; seuls les éléments visibles sont dessinés"""
    co, cols = sh.c, sh.cols

    def vis(a, b=None):
        return (a if b is None else b) > y0 - 240 and a < y1 + 240

    tops = co.tops + [co.floor + 18]
    for k in range(len(SECTIONS)):               # couloir : points de repère (on sent la vitesse) et murs
        a, b = max(tops[k], y0 - 100), min(tops[k + 1], y1 + 100)
        if b <= a:
            continue
        pts = [skia.Point(px, py) for py in range(int(math.ceil(a / 90)) * 90, int(b), 90) for px in range(85, 900, 90)]
        if pts:
            c.drawPoints(skia.Canvas.kPoints_PointMode, pts,
                         skia.Paint(AntiAlias=True, Color=C(mix((0, 0, 0), cols[k], 0.17)), Style=STROKE, StrokeWidth=9, StrokeCap=ROUND))
        for wx in (XL - 9, XR + 9):
            neon_line(c, wx, a, wx, b, 9, cols[k])
    for ax, ay, bx, by, r, s in co.segs:
        if vis(min(ay, by), max(ay, by)):
            neon_line(c, ax, ay, bx, by, r, cols[s])
    for i, (px, py, r, s) in enumerate(co.pegs):
        if vis(py):
            age, who, J = sh.lit_at(("p", i), t)
            p = math.exp(-age * 9) * min(1.0, 0.3 + J)
            col = mix(cols[s], flag_of(who)["col"], p)
            c.drawCircle(px, py, r * (1 + 0.5 * p), P(col))
            c.drawCircle(px - r * 0.2, py - r * 0.2, r * 0.5, P(mix(col, WHITE, 0.75)))
    for i, (px, py, r, s) in enumerate(co.bumpers):
        if vis(py):
            age, who, _ = sh.lit_at(("b", i), t)
            p = math.exp(-age * 9)
            rr, col = r * (1 + 0.16 * p), cols[s]
            c.drawCircle(px, py, rr, P(mix(mix((0, 0, 0), col, 0.25), mix(col, flag_of(who)["col"], 0.5), 0.75 * p)))
            c.drawCircle(px, py, rr - 5, skia.Paint(AntiAlias=True, Color=C(mix(col, WHITE, max(0.2, p))), Style=STROKE, StrokeWidth=10))
            c.drawCircle(px, py, rr * 0.5, skia.Paint(AntiAlias=True, Color=C(mix(mix((0, 0, 0), col, 0.6), WHITE, p)), Style=STROKE, StrokeWidth=5))
    for i, (ax, ay, bx, by, nx, ny, s) in enumerate(co.pads):
        if vis(min(ay, by), max(ay, by)):        # tremplin : barre épaisse qui s'enfonce et s'allume au rebond
            age, _, _ = sh.lit_at(("j", i), t)
            p = math.exp(-age * 8)
            d = 10 * p * math.cos(age * 30)
            neon_line(c, ax - nx * (16 + d), ay - ny * (16 + d), bx - nx * (16 + d), by - ny * (16 + d), 5, mix((0, 0, 0), cols[s], 0.55))
            neon_line(c, ax - nx * d, ay - ny * d, bx - nx * d, by - ny * d, 12, mix(cols[s], GOLD, 0.35), p)
    tm = max(t, 0.0)
    for h in co.holes:
        if vis(h[0]):
            hx = hole_x(h, tm)
            for a, b in plates(h):
                a, b = max(XL + 10, hx + a), min(XR - 10, hx + b)
                if b - a > 6:
                    neon_line(c, a, h[0], b, h[0], 10, cols[h[6]])
    for px, py, ln, w, ph, s in co.spinners:
        if vis(py - ln, py + ln):
            ang = ph + w * tm
            for q in (0, math.pi / 2):
                dx, dy = math.cos(ang + q) * ln, math.sin(ang + q) * ln
                neon_line(c, px - dx, py - dy, px + dx, py + dy, 10, cols[s])
            c.drawCircle(px, py, 24, P(WHITE))
            c.drawCircle(px, py, 13, P(mix((0, 0, 0), cols[s], 0.4)))
    for k, g in enumerate(co.gates):             # portes : deux barres blanches qui s'écartent
        if vis(g):
            q = min(1.0, (t - sh.opened[k]) / 0.18) if k < len(sh.opened) and t > sh.opened[k] else 0.0
            w = GATE_W / 2 * (1 - q)
            if w > 3:
                neon_line(c, MID - GATE_W / 2, g + 9, MID - GATE_W / 2 + w - 4, g + 9, 9, (235, 235, 255))
                neon_line(c, MID + GATE_W / 2 - w + 4, g + 9, MID + GATE_W / 2, g + 9, 9, (235, 235, 255))
    for k, ly in enumerate(co.lines[:-1]):       # lignes laser : la dernière au-dessus est éliminée
        if not vis(ly):
            continue
        done = k < len(sh.closed) and t >= sh.closed[k]
        hot = 1.6 * math.exp(-(t - sh.closed[k]) * 5) if done else (0.8 + 0.2 * math.sin(v * 12) if k == cur else 0.3)
        if hot > 0.03:
            p = P(mix((0, 0, 0), RED, min(1.0, hot)))
            for px in range(int(XL) + 8, int(XR) - 30, 48):
                c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(px, ly - 4, px + 30, ly + 4), 4, 4), p)
        if k == cur and not done:
            text(c, "LAST ONE IS OUT", MID, ly - 46 / z, 44, mix(RED, WHITE, 0.25), 5, 1 / z, 0.92)
            text(c, "SAFE", MID, ly + 150, 40, GREEN, 5, 1 / z, 0.75)
    fy = co.finish
    if vis(fy):                                  # ligne d'arrivée en damier
        p = P((245, 245, 255))
        for j in range(2):
            for q in range(30):
                if (j + q) % 2 == 0:
                    c.drawRect(skia.Rect.MakeXYWH(XL + q * 30, fy - 30 + j * 30, 30, 30), p)
    if vis(co.floor):
        neon_line(c, XL, co.floor + 9, XR, co.floor + 9, 9, cols[-1])


def draw_trails(c, sh, t, on):
    """traînées lisses : trois rubans effilés superposés, de plus en plus courts et lumineux vers la bille"""
    K = 16
    hist = np.array([np.stack(sh.sample(t - k / FPS)[:2], 1) for k in range(K + 1)])     # (K+1, N, 2)
    for i in np.nonzero(on)[0]:
        pts = hist[:, i]
        if np.isnan(pts).any():
            continue
        d = np.gradient(pts, axis=0)
        ln = np.hypot(d[:, 0], d[:, 1])
        if ln.sum() < 12:
            continue
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(ln, 1e-6)[:, None]
        col = flag_of(i)["col"]
        for frac, al in ((1.0, 85), (0.6, 95), (0.34, 110)):
            m = max(3, int(K * frac) + 1)
            w = (R * 0.82 * (1 - np.arange(m) / (m - 1)) ** 0.9)[:, None]
            p = skia.Paint(AntiAlias=True, Color=C(col, al), BlendMode=PLUS)
            p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4))
            c.drawPath(poly(list(pts[:m] + nrm[:m] * w) + list((pts[:m] - nrm[:m] * w)[::-1])), p)


def draw_particles(c, sh, t):
    age = t - sh.p_t
    idx = np.nonzero((age > 0) & (age < sh.p_life))[0]
    if not len(idx):
        return
    a, k = age[idx], sh.p_drag[idx]
    e = np.exp(-k * a)
    q = 1 - a / sh.p_life[idx]
    x = sh.p_x[idx] + sh.p_vx[idx] * (1 - e) / k
    y = sh.p_y[idx] + sh.p_vy[idx] * (1 - e) / k + 0.5 * sh.p_grav[idx] * a * a
    vx, vy = sh.p_vx[idx] * e, sh.p_vy[idx] * e + sh.p_grav[idx] * a
    kind, size, rgb = sh.p_kind[idx], sh.p_size[idx], sh.p_rgb[idx]
    ang = sh.p_rot[idx] + sh.p_rotv[idx] * a
    spd = np.hypot(vx, vy) + 1e-6
    ln = np.clip(spd * 0.03, 4, 40)
    p = skia.Paint(AntiAlias=True, Style=STROKE, BlendMode=PLUS, StrokeCap=ROUND)
    for j in range(len(idx)):
        xj, yj = float(x[j]), float(y[j])
        if kind[j] == 0:                         # étincelle : trait dans le sens du mouvement
            p.setColor(C(rgb[j] * min(1.0, q[j] * 1.6)))
            p.setStrokeWidth(float(size[j]) * 0.6 + 1)
            c.drawLine(xj, yj, xj - float(vx[j] / spd[j] * ln[j]), yj - float(vy[j] / spd[j] * ln[j]), p)
        else:                                    # éclat de verre : petit bâton qui tourne
            hx, hy = math.cos(ang[j]) * size[j] * 1.15, math.sin(ang[j]) * size[j] * 1.15
            p.setColor(C(rgb[j] * min(1.0, q[j] * 1.8) * 0.95))
            p.setStrokeWidth(float(size[j]) * 0.9)
            c.drawLine(xj - hx, yj - hy, xj + hx, yj + hy, p)


def draw_hud(c, sh, fi, v, t, cur):
    """hors des zones de TikTok : la question, le classement en direct, les annonces"""
    tv, va, last_sec = sh.clock.to_video, max(v, 0.0), len(SECTIONS) - 1
    if cur == last_sec:                          # finale : la question devient « A or B? »
        af = va - tv(sh.opened[-1])
        text(c, f"{COUNTRIES[sh.duo[0]]} or {COUNTRIES[sh.duo[1]]}?", SCX, 212, 84, GOLD, 8, 1 + 0.25 * math.exp(-6 * af), fit=860)
    else:
        text(c, TITLE, SCX, 212, 84, WHITE, 8, 1 + 0.07 * math.exp(-5 * va), fit=860)
    slots = sh.slots[fi]
    for i in sorted(range(N), key=lambda i: -slots[i]):      # classement : la tête à gauche, les éliminées à droite
        x, y = 82 + slots[i] * 816 / (N - 1), 316
        dead = i in sh.out_t and t >= sh.out_t[i]
        draw_marble(c, i, x, y, 27, 0.0, dead)
        if dead:
            d = 15 * (1 + 0.6 * math.exp(-(t - sh.out_t[i]) * 5))
            p = skia.Paint(AntiAlias=True, Color=C(RED), Style=STROKE, StrokeWidth=7, StrokeCap=ROUND)
            c.drawLine(x - d, y - d, x + d, y + d, p)
            c.drawLine(x - d, y + d, x + d, y - d, p)
        text(c, flag_of(i)["code"], x, y + 50, 25, (120, 114, 145) if dead else mix(flag_of(i)["col"], WHITE, 0.55), 4)
    for k, (tc, i, _) in enumerate(sh.outs):     # élimination annoncée en grand
        age, life = va - tv(tc), 1.5 if k < len(sh.outs) - 1 else REOPEN + 0.2
        if 0 <= age < life:
            al = min(1.0, (life - age) / 0.25)
            text(c, f"{COUNTRIES[int(i)]} OUT!", SCX, 486, 98, mix(flag_of(int(i))["col"], WHITE, 0.3), 9,
                 1 + 0.7 * math.exp(-age * 11), al, fit=860)
            if k < len(sh.outs) - 1:
                text(c, f"{N - 1 - k} left", SCX, 580, 54, SOFT, 6, 1.0, al * min(1.0, age / 0.15))
    if cur == last_sec and t < sh.tf:
        af = va - tv(sh.opened[-1])
        if af < 1.3:
            al = min(1.0, (1.3 - af) / 0.3)
            text(c, "FINAL!", SCX, 610, 170, GOLD, 11, 1 + 0.6 * math.exp(-af * 9), al * min(1.0, af / 0.1))
            text(c, "first one wins", SCX, 740, 62, WHITE, 6, 1.0, al * min(1.0, af / 0.2))


def draw_win(c, sh, v, sx, sy, r0, ang):
    """arrivée : éclair, puis la bille gagnante vient au centre, en grand, avec rayons et confettis"""
    age = v - sh.clock.to_video(sh.tf)
    i = sh.win
    f = flag_of(i)
    k = ease((age - WIN_DELAY) / 0.5)
    if k <= 0:
        return False
    c.drawRect(skia.Rect.MakeWH(W, H), P((2, 2, 8), 218 * k))
    px, py = sx + (SCX - sx) * k, sy + (905 - sy) * k
    r = r0 + (190 - r0) * k * (1 + 0.04 * math.sin(age * 6))
    rays = skia.Path()
    for j in range(12):                          # rayons tournants
        g = j * math.pi / 6 + v * 0.5
        rays.addPath(poly([(px, py)] + [(px + math.cos(g + q) * 1500, py + math.sin(g + q) * 1500) for q in (-0.11, 0.11)]))
    rp = skia.Paint(AntiAlias=True, Color=C(f["col"], 46 * k), BlendMode=PLUS)
    rp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 7))
    c.drawPath(rays, rp)
    glow_dot(c, px, py, r * 2.3, f["col"], 150 * k)
    b = age - WIN_DELAY - 0.25
    if b > 0:                                    # confettis aux couleurs du drapeau, en trois gerbes
        cf, p = sh.conf, skia.Paint(AntiAlias=True, Style=STROKE)
        m = len(cf["size"]) // 3
        for j, (bx, by) in enumerate(((SCX, 905), (230, 650), (750, 700))):
            a = b - j * 0.4
            if a <= 0:
                continue
            s = slice(j * m, (j + 1) * m)
            e = np.exp(-2.2 * a)
            xs, ys = bx + cf["vx"][s] * (1 - e) / 2.2, by + cf["vy"][s] * (1 - e) / 2.2 + 330 * a * a
            q, rot = np.clip(1 - a / cf["life"][s], 0, 1), cf["rot"][s] + cf["rotv"][s] * a
            for n_ in np.nonzero(q > 0)[0]:
                hx, hy = math.cos(rot[n_]) * cf["size"][s][n_], math.sin(rot[n_]) * cf["size"][s][n_]
                p.setColor(C(cf["rgb"][s][n_], 255 * min(1.0, q[n_] * 2.5)))
                p.setStrokeWidth(float(cf["size"][s][n_]) * 0.8)
                c.drawLine(float(xs[n_] - hx), float(ys[n_] - hy), float(xs[n_] + hx), float(ys[n_] + hy), p)
    draw_marble(c, i, px, py, r, ang + age * 1.2)
    if b > 0:
        text(c, f"{COUNTRIES[i]} WINS!", SCX, 560, 122, mix(f["col"], WHITE, 0.3), 11, 1 + 0.6 * math.exp(-b * 9), fit=860)
        if b > 0.35:
            text(c, "Did you pick it?", SCX, 1262, 76, WHITE, 8, 1 + 0.4 * math.exp(-(b - 0.35) * 9))
    return True


def render(f):
    """dessine l'image f et renvoie le tableau BGRA (H, W, 4). Une image négative montre la chute qui précède
    la première image : c'est vers elle que la fin se fond, pour que la boucle ne se voie pas."""
    sh = G["sh"]
    fi = min(max(int(f), 0), sh.nf - 1)
    v = f / FPS
    t = sh.clock.to_sim(v) if f >= 0 else v
    cx, cy, z = (float(q) for q in sh.cam[fi])
    x, y, ang = sh.sample(t)
    on = ~np.isnan(y)
    cur = min(bisect_right(sh.opened, t), len(SECTIONS) - 1)
    won = t >= sh.tf
    age_win = v - sh.clock.to_video(sh.tf)
    hide = sh.win if won and age_win > WIN_DELAY else -1      # la gagnante est alors dessinée par draw_win
    ids = [int(i) for i in np.argsort(np.where(on, y, -1e9)) if on[i] and i != hide]

    def world(c):
        c.translate(SCX, SCY)
        c.scale(z, z)
        c.translate(-cx, -cy)

    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    c.save()
    world(c)
    draw_course(c, sh, t, v, cur, cy - SCY / z, cy + (H - SCY) / z, z)
    for t0, rx, ry, col, r0, r1, life, wd in sh.rings:
        a = t - t0
        if 0 <= a < life:
            q = a / life
            c.drawCircle(rx, ry, r0 + (r1 - r0) * (1 - (1 - q) ** 2),
                         skia.Paint(AntiAlias=True, Color=C(np.asarray(col) * (1 - q) ** 1.3), BlendMode=PLUS,
                                    Style=STROKE, StrokeWidth=wd * (1 - q) + 1))
    draw_trails(c, sh, t, on)
    draw_particles(c, sh, t)
    for i in ids:
        glow_dot(c, float(x[i]), float(y[i]), R * 2.3, flag_of(i)["col"], 85)
        draw_marble(c, i, float(x[i]), float(y[i]), R, float(ang[i]))
    c.restore()

    # halo lumineux : image réduite, seuillée, floutée, puis ajoutée (avec l'éclair des gros chocs)
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 34, 0) * 1.15
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    fl = float(sh.flash[fi]) if f >= 0 else 0.0
    if fl > 0.004:
        glow += G["amb"] * (255 * fl)
    glow = np.clip(glow, 0, 255).astype(np.float32)
    g = np.repeat(glow, 4, 0)
    cs = np.cumsum(np.concatenate([np.repeat(g[:1], 2, 0), g, np.repeat(g[-1:], 2, 0)]), 0)
    g = np.repeat((cs[4:] - cs[:-4]) / 4, 4, 1)
    cs = np.cumsum(np.concatenate([np.repeat(g[:, :1], 2, 1), g, np.repeat(g[:, -1:], 2, 1)], 1), 1)
    g = ((cs[:, 4:] - cs[:, :-4]) / 4).astype(np.uint8)
    rest = 255 - g
    np.minimum(scene[:, :, :3], rest, out=rest)
    scene[:, :, :3] = rest + g
    # tremblement : la scène se décale, pas les textes
    out = G["out"]
    ox, oy = (int(round(q * sh.shake[fi])) for q in sh.noise[fi]) if f >= 0 else (0, 0)
    out[max(oy, 0):H + min(oy, 0), max(ox, 0):W + min(ox, 0)] = scene[max(-oy, 0):H + min(-oy, 0), max(-ox, 0):W + min(-ox, 0)]
    if oy > 0:
        out[:oy] = out[oy]
    elif oy < 0:
        out[oy:] = out[oy - 1]
    if ox > 0:
        out[:, :ox] = out[:, ox:ox + 1]
    elif ox < 0:
        out[:, ox:] = out[:, ox - 1:ox]

    c = G["s_out"].getCanvas()
    c.save()                                     # les billes, redessinées par-dessus le halo : le verre reste net
    c.translate(ox, oy)
    world(c)
    for i in ids:
        draw_marble(c, i, float(x[i]), float(y[i]), R, float(ang[i]))
    danger = int(sh.last[fi]) if f >= 0 else -1
    if danger >= 0 and on[danger]:               # la dernière : cerclée de rouge
        c.drawCircle(float(x[danger]), float(y[danger]), R + 8,
                     skia.Paint(AntiAlias=True, Color=C(RED, 150 + 100 * math.sin(v * 14)), Style=STROKE, StrokeWidth=6))
    c.restore()
    c.drawRect(skia.Rect.MakeWH(W, 455), G["band"])
    sx, sy, rr = SCX + (x - cx) * z + ox, SCY + (y - cy) * z + oy, R * z
    if not won:
        for i in ids:                            # noms au-dessus des billes, flèche pour celles sorties par le haut
            fg = flag_of(i)
            al = float(sh.lab[fi, i]) * float(np.clip((sy[i] - rr - 24 - 415) / 30, 0, 1))
            if al > 0.02:
                text(c, COUNTRIES[i], float(np.clip(sx[i], 120, 860)), float(sy[i] - rr - 24), 34,
                     RED if i == danger else mix(fg["col"], WHITE, 0.55), 5, 1.0, al)
            if sy[i] + rr < 400 and f >= 0:
                ax = float(np.clip(sx[i], 70, 910))
                c.drawPath(poly([(ax, 404), (ax - 20, 436), (ax + 20, 436)]), P(fg["col"]))
                text(c, fg["code"], ax, 458, 26, mix(fg["col"], WHITE, 0.55), 4)
    draw_hud(c, sh, fi, v, t, cur)
    if won:
        if age_win < 0.3:
            c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Color=C(WHITE, 140 * (1 - age_win / 0.3)), BlendMode=PLUS))
        w = sh.win
        draw_win(c, sh, v, float(sx[w]), float(sy[w]), rr, float(ang[w]))
    return out


def frame(f):
    """l'image f de la vidéo ; les dernières se fondent dans la chute qui précède la première image"""
    sh = G["sh"]
    left = sh.nf - f
    if 1 <= left <= LOOP:
        a = render(f).astype(np.uint16)
        k = int(256 * ease(1 - (left - 1) / LOOP))
        return ((a * (256 - k) + render(-left).astype(np.uint16) * k) >> 8).astype(np.uint8)
    return render(f)


def frame_bytes(f):
    return frame(f).tobytes()


def save_png(arr, path):
    data = skia.Image.fromarray(np.ascontiguousarray(arr), colorType=skia.kBGRA_8888_ColorType).encodeToData()
    with open(path, "wb") as fh:
        fh.write(bytes(data))


# ---------------------------------------------------------------- programme
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="graine de la course (sinon recherche automatique)")
    ap.add_argument("--start", type=int, default=0, help="première graine essayée par la recherche")
    ap.add_argument("--tries", type=int, default=3000, help="nombre de courses simulées par la recherche")
    ap.add_argument("--out", default="marble_race_v2.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None,
                    help="exporte des images PNG sans ffmpeg : secondes séparées par des virgules, ou out1 à out6 "
                         "(éliminations), final (début de la finale), win (victoire), loop (fondu de fin), last")
    ap.add_argument("--frames-dir", default="frames_v2", help="dossier des images de --frames")
    ap.add_argument("--wav", default=None, help="exporte le son seul en WAV, sans ffmpeg")
    a = ap.parse_args()
    missing = [n for n in COUNTRIES if n not in FLAGS]
    if missing or N != 8:
        sys.exit(f"Il faut 8 pays, tous présents dans FLAGS (manquants : {missing}).")
    if a.seed is None:
        best = find_seed(a.start, a.tries, verbose=True)
        a.seed = best["seed"]
        print(f"Graine retenue : {a.seed} (note {best['score']:.2f}, {best['lead_changes']} changements de tête, "
              f"{best['final_swaps']} dans la finale, écart à l'arrivée {best['final_gap']} px)", flush=True)
    _, known = get_race(a.seed)
    init(a.seed)
    sh = G["sh"]
    print(sh.describe(), flush=True)
    print(f"Course {'relue dans' if known else 'simulée puis enregistrée dans'} {os.path.basename(race_path(a.seed))}", flush=True)
    tv = sh.clock.to_video
    if a.wav:
        os.makedirs(os.path.dirname(os.path.abspath(a.wav)), exist_ok=True)
        st, info = build_audio(sh)
        write_wav(a.wav, st)
        print(f"Son écrit : {a.wav} ({len(st) / SR:.3f} s)")
        print(f"  crête {20 * math.log10(info['peak']):.2f} dB, {info['clipped']} échantillon saturé, limiteur "
              f"{info['limit_db']:.1f} dB au plus, actif {100 * info['limit_active']:.2f} % du temps")
        print(f"  niveau moyen {info['rms']:.1f} dB, première seconde {info['first_second']:.1f} dB, victoire "
              f"{info['win']:.1f} dB, dernière demi-seconde {info['last']:.1f} dB")
        print("  niveau par section (dB) : " + "  ".join(f"{j + 1}: {x:.1f}" for j, x in enumerate(info["sections"])))
    if a.frames:
        os.makedirs(a.frames_dir, exist_ok=True)
        special = {"last": sh.nf - 1, "loop": sh.nf - LOOP // 2, "final": int((tv(sh.opened[-1]) + 0.5) * FPS),
                   "win": int((tv(sh.tf) + 1.7) * FPS)}
        special.update({f"out{k + 1}": int((tv(o[0]) + 0.12) * FPS) for k, o in enumerate(sh.outs)})
        for tok in a.frames.split(","):
            tok = tok.strip()
            f = special[tok] if tok in special else int(round(float(tok) * FPS))
            f = min(max(f, 0), sh.nf - 1)
            path = os.path.join(a.frames_dir, f"mr2_{f:05d}_{f / FPS:06.3f}s.png")
            save_png(frame(f), path)
            print("Image écrite :", path, flush=True)
    if a.wav or a.frames:
        return
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg est introuvable : le mp4 ne peut pas être écrit ici. "
                 "Sans ffmpeg, utiliser --frames (images PNG) et --wav (son).")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        st, info = build_audio(sh)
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
                for i, d in enumerate(pool.imap(frame_bytes, range(sh.nf), chunksize=4)):
                    ff.stdin.write(d)
                    if i % 300 == 0:
                        print(f"  image {i}/{sh.nf}", flush=True)
        else:
            for i in range(sh.nf):
                ff.stdin.write(frame_bytes(i))
                if i % 300 == 0:
                    print(f"  image {i}/{sh.nf}", flush=True)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg a échoué.")
    print(f"Vidéo écrite : {a.out} ({sh.D:.2f} s, graine {a.seed})")


if __name__ == "__main__":
    main()
