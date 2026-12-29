#!/usr/bin/env python3
"""
Ball Duel : génère un duel de balles à compétences en vidéo verticale (1080x1920).

Chaque balle a 100 PV et une compétence qui devient plus forte à chaque coup réussi :
    FIRE   laisse une traînée de feu, de plus en plus longue
    ICE    fait tourner des éclats de glace qui ralentissent, de plus en plus nombreux
    VOLT   lance un éclair quand l'ennemi est à portée, portée de plus en plus grande
    VENOM  empoisonne à chaque contact, le poison s'accumule
    SWARM  libère des mini balles qui attaquent, de plus en plus souvent
    VAMP   vole des PV à chaque contact, de plus en plus

Le script simule beaucoup de duels et garde le plus serré (retournements,
gagnant presque mort), puis rend la vidéo. Sons 100 % synthétisés.

Dépendances : pip install pygame-ce numpy   +  ffmpeg dans le PATH

Exemples :
    python ball_duel.py FIRE ICE
    python ball_duel.py VOLT VENOM --min 61 --max 80 --out volt_venom.mp4
    python ball_duel.py VOLT SWARM --short          # environ 40 s, choc dès la première seconde
    python ball_duel.py FIRE ICE --seed 42          # refait exactement ce duel
    python ball_duel.py --balance                   # tableau des taux de victoire
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

# ---------------------------------------------------------------- réglages
W, H = 1080, 1920
FPS = 60
SUB = 3
AX, AY, AS = 90, 530, 900          # arène : coin haut gauche et côté
R = 76.0                           # rayon des balles
HP = 100
SPEED = 780.0
OVERTIME = 50.0                    # secondes avant la mort subite (dégâts x2)
END_HOLD = 3.4
# version courte (--short) : choc d'ouverture dès la première seconde, mort subite avancée
SHORT_OVERTIME = 22.0
SHORT_HOLD = 2.4
OPENING_DMG = 15

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)

FIGHTERS = {
    "FIRE":  dict(col=(255, 106, 40),  skill="FIRE TRAIL"),
    "ICE":   dict(col=(80, 205, 255),  skill="ICE SHARDS"),
    "VOLT":  dict(col=(255, 224, 60),  skill="ZAP RANGE"),
    "VENOM": dict(col=(90, 255, 110),  skill="POISON"),
    "SWARM": dict(col=(255, 95, 200),  skill="MINI BALLS"),
    "VAMP":  dict(col=(255, 50, 80),   skill="LIFE STEAL"),
}

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


# ---------------------------------------------------------------- simulation
class Ball:
    def __init__(self, kind, x, y, ang):
        self.kind, self.x, self.y = kind, x, y
        self.vx, self.vy = math.cos(ang) * SPEED, math.sin(ang) * SPEED
        self.hp = HP
        self.hits = 0               # coups réussis = niveau de la compétence
        self.slow = 0.0
        self.poison = 0
        self.ptick = 0.0
        self.flames = []            # [x, y, âge, vie]
        self.drop = 0.0
        self.tick = 0.0
        self.spin = 0.0
        self.cool = [0.0] * 8
        self.charge = 0.0
        self.minis = []             # [x, y, vx, vy, vies]
        self.spawn = 0.0

    # valeurs dérivées du niveau
    def flame_life(self):
        return min(4.0, 1.0 + 0.045 * self.hits)

    def shards(self):
        return min(8, 3 + self.hits // 9)

    def shard_pos(self, i):
        a = self.spin + i * 2 * math.pi / self.shards()
        d = R + 46
        return self.x + math.cos(a) * d, self.y + math.sin(a) * d, a

    def zap_range(self):
        return min(900, 270 + 9 * self.hits)

    def spawn_every(self):
        return max(0.6, 1.45 - 0.02 * self.hits)

    def steal(self):
        return 1 + self.hits // 14

    def stat(self, foe):
        return {"FIRE": lambda: f"{self.flame_life():.1f}s",
                "ICE": lambda: f"{self.shards()}",
                "VOLT": lambda: f"{self.zap_range() / 100:.1f}m",
                "VENOM": lambda: f"x{foe.poison}",
                "SWARM": lambda: f"{len(self.minis)}",
                "VAMP": lambda: f"{self.steal()} HP"}[self.kind]()


class Duel:
    """Simulation déterministe, avancée image par image."""

    def __init__(self, a, b, seed, short=False):
        self.rng = random.Random(f"{a}-{b}-{seed}")
        rg = self.rng
        self.balls = [Ball(a, 200, 450, rg.uniform(-0.9, 0.9)),
                      Ball(b, AS - 200, 450, math.pi + rg.uniform(-0.9, 0.9))]
        self.short = short
        self.ot_at = SHORT_OVERTIME if short else OVERTIME
        self.hold = SHORT_HOLD if short else END_HOLD
        self.opened = not short     # choc d'ouverture déjà joué ?
        if short:                   # déjà lancées l'une vers l'autre à la première image
            for q, side in zip(self.balls, (-1, 1)):
                q.x = AS / 2 + side * (R + 190)
                q.y = AS / 2 + side * rg.uniform(-45, 45)
                q.vx, q.vy = -side * SPEED * 1.25, 0.0
                q.hits = 8
        self.t = 0.0                # temps de combat
        self.frame = 0              # image vidéo
        self.freeze = 0             # arrêt sur image à l'impact
        self.touching = False
        self.over = None            # (image, gagnant)
        self.overtime = False
        self.events = []            # (image, type, données)
        self.history = []           # PV à chaque image

    def ev(self, kind, **d):
        self.events.append((self.frame, kind, d))

    def hurt(self, foe_i, dmg, x, y, how):
        foe, me = self.balls[foe_i], self.balls[1 - foe_i]
        if self.over or foe.hp <= 0:
            return
        dmg *= 2 if self.overtime else 1
        foe.hp = max(0, foe.hp - dmg)
        me.hits += 1
        self.ev("hit", target=foe_i, dmg=dmg, x=x, y=y, how=how, hp=foe.hp)
        if dmg >= 3:
            self.freeze = max(self.freeze, 3)
        if foe.hp == 0:
            self.over = (self.frame, 1 - foe_i)
            self.freeze = 26
            self.ev("ko", target=foe_i, x=foe.x, y=foe.y)

    def step(self):
        self.frame += 1
        if self.freeze > 0:
            self.freeze -= 1
        else:
            for _ in range(SUB):
                self._sub(1 / FPS / SUB)
        self.history.append((self.balls[0].hp, self.balls[1].hp))

    def _move(self, b, foe, h):
        if not self.over:           # légère attraction : pas de temps mort
            dx, dy = foe.x - b.x, foe.y - b.y
            d = math.hypot(dx, dy) or 1
            b.vx += dx / d * 260 * h
            b.vy += dy / d * 260 * h
        sp = math.hypot(b.vx, b.vy) or 1
        want = SPEED * (1.2 if self.overtime else 1.0)
        k = 1 + (want / sp - 1) * min(1, h * 6)
        b.vx *= k
        b.vy *= k
        b.slow = max(0.0, b.slow - h)
        f = 0.5 if b.slow > 0 else 1.0
        b.x += b.vx * h * f
        b.y += b.vy * h * f
        for ax, v in (("x", "vx"), ("y", "vy")):
            p = getattr(b, ax)
            if p < R or p > AS - R:
                setattr(b, ax, min(max(p, R), AS - R))
                vel = getattr(b, v)
                if (p < R) == (vel < 0):
                    a = self.rng.uniform(-0.12, 0.12)
                    setattr(b, v, -vel)
                    c, s = math.cos(a), math.sin(a)
                    b.vx, b.vy = b.vx * c - b.vy * s, b.vx * s + b.vy * c
                    self.ev("wall", x=b.x, y=b.y, who=self.balls.index(b), axis=ax)

    def _sub(self, h):
        self.t += h
        if self.over:
            w = self.balls[self.over[1]]
            self._move(w, self.balls[1 - self.over[1]], h * 0.6)
            w.spin += 3.2 * h
            return
        if not self.overtime and self.t >= self.ot_at:
            self.overtime = True
            self.ev("overtime")
        a, b = self.balls
        self._move(a, b, h)
        self._move(b, a, h)
        dx, dy = b.x - a.x, b.y - a.y
        d = math.hypot(dx, dy) or 1e-6
        if d < 2 * R:
            nx, ny = dx / d, dy / d
            pen = (2 * R - d) / 2
            a.x -= nx * pen; a.y -= ny * pen
            b.x += nx * pen; b.y += ny * pen
            rel = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny
            if rel < 0:
                a.vx += rel * nx; a.vy += rel * ny
                b.vx -= rel * nx; b.vy -= rel * ny
            if not self.touching:
                mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
                self.ev("clash", x=mx, y=my)
                if not self.opened:
                    self._opening(mx, my)
                for i in (0, 1):
                    self._contact(i, mx, my)
            self.touching = True
        elif d > 2 * R + 12:
            self.touching = False
        for i in (0, 1):
            self._skill(i, h)

    def _opening(self, x, y):
        """Premier choc : gros coup des deux côtés et compétences déclenchées."""
        self.opened = True
        self.ev("opening", x=x, y=y)
        for i in (0, 1):
            me, foe = self.balls[i], self.balls[1 - i]
            if me.kind == "VOLT":
                self.ev("bolt", who=i, x=me.x, y=me.y, x2=foe.x, y2=foe.y)
            elif me.kind == "SWARM":
                for j in range(3):
                    an = j * math.pi * 2 / 3 + 0.3
                    me.minis.append([me.x, me.y, math.cos(an) * 520, math.sin(an) * 520, 0.0])
            elif me.kind == "VENOM":
                foe.poison += 4
            self.hurt(1 - i, OPENING_DMG, foe.x, foe.y, me.kind)
        self.freeze = 7

    def _contact(self, i, x, y):
        me, foe = self.balls[i], self.balls[1 - i]
        if self.over:
            return
        if me.kind == "VENOM":
            foe.poison += 1
            self.hurt(1 - i, 1, x, y, "VENOM")
        elif me.kind == "VAMP":
            n = me.steal()
            self.hurt(1 - i, n, x, y, "VAMP")
            heal = min(HP - me.hp, n // 2)
            if heal > 0:
                me.hp += heal
                self.ev("heal", who=i, n=heal, x=me.x, y=me.y)

    def _skill(self, i, h):
        me, foe = self.balls[i], self.balls[1 - i]
        fi = 1 - i
        if self.over:
            return
        if me.kind == "FIRE":
            me.drop -= h
            if me.drop <= 0:
                me.drop = 0.03
                me.flames.append([me.x, me.y, 0.0, me.flame_life()])
            for f in me.flames:
                f[2] += h
            me.flames = [f for f in me.flames if f[2] < f[3]]
            me.tick -= h
            if me.tick <= 0:
                for f in me.flames:
                    if math.hypot(f[0] - foe.x, f[1] - foe.y) < R + 14 and f[2] > 0.12:
                        me.tick = 0.265
                        n = math.hypot(f[0] - foe.x, f[1] - foe.y) or 1
                        self.hurt(fi, 1, foe.x + (f[0] - foe.x) / n * R,
                                  foe.y + (f[1] - foe.y) / n * R, "FIRE")
                        break
        elif me.kind == "ICE":
            me.spin += 3.2 * h
            for j in range(8):
                me.cool[j] -= h
            for j in range(me.shards()):
                x, y, _ = me.shard_pos(j)
                if me.cool[j] <= 0 and math.hypot(x - foe.x, y - foe.y) < R + 20:
                    me.cool[j] = 0.215
                    foe.slow = 0.25
                    self.hurt(fi, 1, x, y, "ICE")
        elif me.kind == "VOLT":
            me.charge = min(1.0, me.charge + h / 1.2)
            if me.charge >= 1 and math.hypot(foe.x - me.x, foe.y - me.y) < me.zap_range():
                me.charge = 0.0
                self.ev("bolt", who=i, x=me.x, y=me.y, x2=foe.x, y2=foe.y)
                self.hurt(fi, 2, foe.x, foe.y, "VOLT")
        elif me.kind == "VENOM":
            if foe.poison:
                me.ptick += h * foe.poison / 22.5
                if me.ptick >= 1:
                    me.ptick -= 1
                    self.hurt(fi, 1, foe.x, foe.y - R, "VENOM")
        elif me.kind == "SWARM":
            me.spawn += h
            if me.spawn >= me.spawn_every() and len(me.minis) < 14:
                me.spawn = 0.0
                an = self.rng.uniform(0, 2 * math.pi)
                me.minis.append([me.x, me.y, math.cos(an) * 520, math.sin(an) * 520, 0.0])
                self.ev("spawn", x=me.x, y=me.y)
            keep = []
            for m in me.minis:
                m[0] += m[2] * h
                m[1] += m[3] * h
                m[4] += h
                for q in (0, 1):
                    if m[q] < 20 or m[q] > AS - 20:
                        m[q] = min(max(m[q], 20), AS - 20)
                        m[q + 2] = abs(m[q + 2]) * (1 if m[q] < AS / 2 else -1)
                if math.hypot(m[0] - foe.x, m[1] - foe.y) < R + 18:
                    self.hurt(fi, 2, m[0], m[1], "SWARM")
                    continue
                if m[4] < 7:
                    keep.append(m)
            me.minis = keep


def run(a, b, seed, short=False, max_t=130):
    d = Duel(a, b, seed, short)
    while not d.over and d.frame < max_t * FPS:
        d.step()
    return d


def drama(d):
    """Note de suspense : retournements, fin serrée, pas de temps mort."""
    hist = np.array(d.history)
    diff = hist[:, 0] - hist[:, 1]
    sign = 0
    changes = 0
    for x in diff[::6]:
        s = 1 if x > 3 else -1 if x < -3 else 0
        if s and s != sign:
            changes += sign != 0
            sign = s
    w = d.over[1]
    lead = diff if w == 0 else -diff
    behind = -min(0, lead[len(lead) // 4:].min())        # retard remonté par le gagnant
    hits = [f for f, k, _ in d.events if k == "hit"]
    gap = np.diff([0] + hits).max() / FPS
    at = lambda t: hist[min(len(hist) - 1, t * FPS)].sum()
    early = 200 - at(10) + (200 - at(25)) / 2    # ça tape dès le début
    return min(early, 45) * 0.9 + min(changes, 5) * 4 + min(behind, 25) * 0.6 - d.balls[w].hp * 1.2 - max(0, gap - 3) * 6 - max(0, hits[0] / FPS - 2) * 6


def _job(args):
    """Un duel simulé, résumé pour les calculs en parallèle : (gagnant, durée, suspense)."""
    d = run(*args)
    mid = sum(d.history[min(len(d.history) - 1, 35 * FPS)]) / 2
    return (d.over[1] if d.over else None, d.frame / FPS, drama(d) if d.over else 0, mid)


def find_seed(a, b, tmin, tmax, start, tries, short=False):
    hold = SHORT_HOLD if short else END_HOLD
    seeds = range(start, start + tries)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_job, [(a, b, s, short) for s in seeds], chunksize=8))
    best = max(((r[2], s) for r, s in zip(res, seeds)
                if r[0] is not None and tmin <= r[1] + hold <= tmax), default=None)
    if best is None:
        sys.exit("Aucun duel dans cette durée : élargis --min/--max ou augmente --tries.")
    return best[1]


def balance(n=40):
    names = list(FIGHTERS)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_job, [(a, b, s) for a, b in pairs for s in range(n)], chunksize=10))
    for i, (a, b) in enumerate(pairs):
        part = res[i * n:(i + 1) * n]
        win = sum(r[0] == 0 for r in part) / n * 100
        print(f"{a:>6} {win:3.0f}% / {100 - win:3.0f}% {b:6} durée moyenne {np.mean([r[1] for r in part]):.0f} s, "
              f"PV moyens à 35 s : {np.mean([r[3] for r in part]):.0f}")


# ---------------------------------------------------------------- audio
SR = 44100
PENTA = [0, 3, 5, 7, 10]


def scale(i, base=220.0):
    return base * 2 ** ((12 * (i // 5) + PENTA[i % 5]) / 12)


def tone(freq, dur, partials, vel):
    t = np.arange(int(SR * dur)) / SR
    out = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * k) for r, a, k in partials)
    return out * np.minimum(1, t / 0.002) * vel


def noise(dur, decay, vel, rng, smooth=1):
    n = rng.standard_normal(int(SR * dur))
    if smooth > 1:
        n = np.convolve(n, np.ones(smooth) / smooth, "same") * math.sqrt(smooth)
    return n * np.exp(-np.arange(len(n)) / SR * decay) * vel


def kick(vel=1.0, f0=150, f1=42, dur=0.4):
    t = np.arange(int(SR * dur)) / SR
    ph = 2 * np.pi * (f1 * t + (f0 - f1) / 30 * (1 - np.exp(-30 * t)))
    return np.sin(ph) * np.exp(-t * 9) * vel


MARIMBA = [(1, 1, 9), (3.93, 0.3, 22), (9.2, 0.1, 40)]
GLASS = [(1, 1, 5), (2.76, 0.5, 8), (5.4, 0.25, 13), (8.9, 0.1, 20)]
PLUCK = [(1, 1, 8), (2, 0.6, 11), (3, 0.4, 14), (4, 0.25, 18)]
TIMBRE = {"FIRE": (MARIMBA, 220), "ICE": (GLASS, 440), "VOLT": (PLUCK, 220),
          "VENOM": (MARIMBA, 330), "SWARM": (GLASS, 330), "VAMP": (PLUCK, 165)}


def build_audio(d, total, path):
    buf = np.zeros(int(SR * (total + 4)))
    rng = np.random.default_rng(3)

    def add(sig, t):
        i = int(t * SR)
        j = min(len(buf), i + len(sig))
        if i < j:
            buf[i:j] += sig[: j - i]

    end = d.over[0] / FPS
    ot = next((f / FPS for f, k, _ in d.events if k == "overtime"), None)
    # pulsation discrète : accélère en mort subite, se tait au KO
    t, beat = 0.0, 0
    bass = [55.0, 55.0, 65.4, 49.0]
    while t < end - 0.05:
        fast = ot is not None and t >= ot
        add(kick(0.30 if fast else 0.22), t)
        if beat % 2 == 0:
            add(tone(bass[(beat // 8) % 4] * 2, 0.35, [(1, 1, 7), (2, 0.4, 10)], 0.13), t)
        add(noise(0.05, 90, 0.03, rng), t + (0.21 if fast else 0.27))
        t += 0.42 if fast else 0.54
        beat += 1
    last = -1.0
    for f, k, e in d.events:
        t = f / FPS
        if k == "wall":
            add(tone(130, 0.12, [(1, 1, 30), (2.3, 0.3, 50)], 0.13), t)
        elif k == "clash":
            add(kick(0.55, 230, 70, 0.25), t)
            add(noise(0.08, 60, 0.10, rng, 4), t)
        elif k == "hit":
            # la note monte quand la cible perd ses PV : la tension s'entend
            part, base = TIMBRE[e["how"]]
            step = int((HP - e["hp"]) / HP * 14)
            vel = 0.30 + 0.05 * min(e["dmg"], 6)
            if t - last < 0.03:
                vel *= 0.5
            last = t
            add(tone(scale(step, base), 0.7, part, vel), t)
            if e["how"] == "FIRE":
                add(noise(0.18, 22, 0.07, rng, 3), t)
        elif k == "opening":
            add(kick(1.2, 210, 38, 0.8), t)
            add(noise(0.7, 7, 0.28, rng, 8), t)
        elif k == "bolt":
            add(noise(0.22, 18, 0.20, rng), t)
        elif k == "heal":
            add(tone(880, 0.4, GLASS, 0.10), t + 0.08)
        elif k == "overtime":
            for j in range(3):
                add(tone(440, 0.22, [(1, 1, 6), (2, 0.5, 6), (3, 0.3, 6)], 0.28), t + j * 0.2)
        elif k == "ko":
            add(kick(1.3, 200, 34, 1.0), t)
            add(noise(1.4, 4, 0.30, rng, 10), t)
            for j, s in enumerate([0, 2, 3, 5, 7, 8, 10]):
                add(tone(scale(s, 220), 2.2, GLASS, 0.24), t + 0.55 + j * 0.08)
            add(tone(110, 2.5, PLUCK[:2], 0.3), t + 0.55)
    n = int(SR * 1.1)
    ir = np.random.default_rng(7).standard_normal(n) * np.exp(-np.arange(n) / SR * 6) * 0.022
    ir[0] = 1.0
    nfft = 1 << (len(buf) + n).bit_length()
    wet = np.fft.irfft(np.fft.rfft(buf, nfft) * np.fft.rfft(ir, nfft), nfft)[: int(SR * total)]
    wet = np.tanh(wet * 1.5)
    wet *= 0.57 / np.abs(wet).max()
    fade = int(SR * 0.4)
    wet[-fade:] *= np.linspace(1, 0, fade)
    st = np.stack([wet, np.roll(wet, 200) * 0.97], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- dessin
_fonts, _texts = {}, {}


def font(size):
    if size not in _fonts:
        path = next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)
        _fonts[size] = pygame.font.Font(path, size)
    return _fonts[size]


def text(txt, size, col=(255, 255, 255), outline=5):
    key = (txt, size, col, outline)
    if key not in _texts:
        if len(_texts) > 900:
            _texts.clear()
        f = font(size)
        base = f.render(txt, True, col)
        s = pygame.Surface((base.get_width() + 2 * outline, base.get_height() + 2 * outline), pygame.SRCALPHA)
        sh = f.render(txt, True, (0, 0, 0))
        for i in range(20 if outline else 0):
            a = i * math.pi / 10
            s.blit(sh, (outline + math.cos(a) * outline, outline + math.sin(a) * outline))
        s.blit(base, (outline, outline))
        _texts[key] = s
    return _texts[key]


def put(dst, s, x, y, anchor=0.5):
    dst.blit(s, (x - s.get_width() * anchor, y - s.get_height() / 2))


def mix(a, b, k):
    return tuple(int(x + (y - x) * k) for x, y in zip(a, b))


def dim(c, k):
    return tuple(int(min(255, max(0, x * k))) for x in c)


def ball_sprite(col, r):
    """Balle ombrée, lissée, avec un liseré clair."""
    n = int(r) + 4
    yy, xx = np.mgrid[-n:n, -n:n] + 0.5
    d = np.hypot(xx, yy)
    light = np.clip(1 - np.hypot(xx + r * 0.35, yy + r * 0.4) / (1.7 * r), 0, 1)
    base = np.array(col, float)
    rgb = base * (0.38 + 0.72 * light[..., None])
    rim = np.clip(1 - np.abs(d - (r - 4)) / 4, 0, 1)[..., None]
    rgb = rgb * (1 - rim) + (base * 0.45 + 255 * 0.55) * rim
    s = pygame.Surface((2 * n, 2 * n), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(s)[:] = np.clip(rgb, 0, 255).transpose(1, 0, 2).astype(np.uint8)
    pygame.surfarray.pixels_alpha(s)[:] = (np.clip(r - d + 0.5, 0, 1) * 255).T.astype(np.uint8)
    return s


def blob(r, col):
    """Tache lumineuse à fondre en additif."""
    n = int(r)
    yy, xx = np.mgrid[-n:n, -n:n] + 0.5
    k = np.clip(1 - np.hypot(xx, yy) / r, 0, 1) ** 1.6
    s = pygame.Surface((2 * n, 2 * n))
    pygame.surfarray.blit_array(s, (k.T[..., None] * np.array(col)).astype(np.uint8))
    return s


ADD = pygame.BLEND_ADD


class Renderer:
    GS = 4

    def __init__(self, d, a, b, title):
        pygame.font.init()
        self.d = d
        self.rng = random.Random(5)
        self.names = (a, b)
        self.cols = [FIGHTERS[a]["col"], FIGHTERS[b]["col"]]
        self.sprites = [ball_sprite(c, R) for c in self.cols]
        self.white = ball_sprite((255, 255, 255), R)
        self.minis = [ball_sprite(c, 18) for c in self.cols]
        # flammes : 10 âges, du jaune au rouge sombre
        self.flame = []
        for j in range(10):
            k = j / 9
            c = mix((255, 170, 60), (190, 30, 10), min(1, k * 1.4))
            self.flame.append(blob(54 - 18 * k, dim(c, 0.55 * (1 - k) + 0.16)))
        self.screen = pygame.Surface((W, H))
        self.glow = pygame.Surface((W // self.GS, H // self.GS))
        self.bg = self._background()
        self.title = title
        self.parts, self.floats, self.bolts, self.shocks = [], [], [], []
        self.flash = [0.0, 0.0]
        self.shown = [float(HP), float(HP)]
        self.shake = 0.0
        self.wall = 0.0
        self.seen = 0
        self.ot_frame = None
        self.trails = [[], []]

    def _background(self):
        s = pygame.Surface((W, H))
        for y in range(H):
            s.fill(mix(BG_TOP, BG_BOT, y / H), (0, y, W, 1))
        s.fill((9, 8, 20), (AX, AY, AS, AS))
        for i in range(1, 10):
            q = i * AS // 10
            pygame.draw.line(s, (20, 18, 38), (AX + q, AY), (AX + q, AY + AS))
            pygame.draw.line(s, (20, 18, 38), (AX, AY + q), (AX + AS, AY + q))
        return s

    def burst(self, x, y, col, n, v0, v1, life, size):
        for _ in range(n):
            a = self.rng.uniform(0, 2 * math.pi)
            v = self.rng.uniform(v0, v1)
            lf = life * self.rng.uniform(0.6, 1.2)
            self.parts.append([x, y, math.cos(a) * v, math.sin(a) * v, lf, lf, col, self.rng.uniform(0.6, 1.2) * size])

    def consume(self):
        for f, k, e in self.d.events[self.seen:]:
            if k == "hit":
                c = FIGHTERS[e["how"]]["col"]
                self.flash[e["target"]] = 1.0
                self.burst(e["x"], e["y"], c, 6 + 3 * min(e["dmg"], 6), 120, 520, 0.45, 5)
                self.floats.append([e["x"] + self.rng.uniform(-20, 20), e["y"] - 20, 0.0, f"-{e['dmg']}", mix(c, (255, 255, 255), 0.35), min(76, 44 + 7 * e["dmg"])])
                self.shake = max(self.shake, 1.5 + 1.6 * min(e["dmg"], 8))
            elif k == "heal":
                self.floats.append([e["x"], e["y"] - R, 0.0, f"+{e['n']}", (120, 255, 150), 50])
            elif k == "clash":
                self.burst(e["x"], e["y"], (255, 255, 255), 10, 150, 480, 0.35, 4)
                self.shake = max(self.shake, 4)
            elif k == "wall":
                self.wall = 1.0
                self.burst(e["x"], e["y"], self.cols[e["who"]], 4, 100, 300, 0.3, 3)
            elif k == "bolt":
                pts = [(e["x"], e["y"])]
                for j in range(1, 9):
                    q = j / 9
                    pts.append((e["x"] + (e["x2"] - e["x"]) * q + self.rng.uniform(-34, 34),
                                e["y"] + (e["y2"] - e["y"]) * q + self.rng.uniform(-34, 34)))
                self.bolts.append([pts + [(e["x2"], e["y2"])], 1.0])
            elif k == "opening":
                for i, q in enumerate(self.d.balls):
                    self.burst(e["x"], e["y"], self.cols[i], 90, 200, 1500, 0.9, 8)
                self.shocks.append([e["x"], e["y"], 50.0, 1.0, (255, 255, 255)])
                self.shake = 34
            elif k == "overtime":
                self.ot_frame = f
                self.shake = 14
            elif k == "ko":
                c = self.cols[e["target"]]
                self.burst(e["x"], e["y"], c, 240, 100, 1300, 1.5, 9)
                self.burst(e["x"], e["y"], (255, 255, 255), 70, 100, 900, 0.9, 6)
                self.shocks.append([e["x"], e["y"], 60.0, 1.0, c])
                self.shake = 30
        self.seen = len(self.d.events)

    def draw(self):
        d, sc, gl, GS = self.d, self.screen, self.glow, self.GS
        self.consume()
        dt = 1 / FPS
        moving = d.freeze == 0
        self.shake *= math.exp(-dt * 10)
        self.wall *= math.exp(-dt * 7)
        ox = AX + self.rng.uniform(-1, 1) * self.shake
        oy = AY + self.rng.uniform(-1, 1) * self.shake
        sc.blit(self.bg, (0, 0))
        gl.fill((0, 0, 0))
        sc.set_clip((AX - 6, AY - 6, AS + 12, AS + 12))
        gl.set_clip((AX // GS, AY // GS, AS // GS, AS // GS))

        dead = 1 - d.over[1] if d.over else None
        for i, b in enumerate(d.balls):
            for x, y, age, life in b.flames:
                k = age / life
                fl = self.flame[min(9, int(k * 10))]
                jx, jy = math.sin(x * 9 + d.t * 13) * 5, math.cos(y * 7 + d.t * 15) * 5 - 10 * k
                sc.blit(fl, (ox + x + jx - fl.get_width() / 2, oy + y + jy - fl.get_height() / 2), special_flags=ADD)
                if self.rng.random() < 0.012 and moving:
                    self.parts.append([x, y, self.rng.uniform(-30, 30), -self.rng.uniform(60, 160), 0.6, 0.6, (255, 150, 50), 3])
            for m in b.minis:
                spr = self.minis[i]
                sc.blit(spr, (ox + m[0] - spr.get_width() / 2, oy + m[1] - spr.get_height() / 2))
                pygame.draw.circle(gl, self.cols[i], ((ox + m[0]) / GS, (oy + m[1]) / GS), 6)
            if b.kind == "VOLT" and i != dead:
                pygame.draw.circle(sc, dim(self.cols[i], 0.32 + 0.4 * b.charge), (ox + b.x, oy + b.y), b.zap_range() - R, 3)

        for s in self.shocks:
            s[2] += 1100 * dt
            s[3] -= dt * 1.3
            if s[3] > 0:
                for tgt, z in ((sc, 1), (gl, GS)):
                    pygame.draw.circle(tgt, dim(s[4], s[3]), ((ox + s[0]) / z, (oy + s[1]) / z), s[2] / z, max(2, int(12 * s[3] / z)))

        for i, b in enumerate(d.balls):
            if i == dead:
                continue
            c = self.cols[i]
            tr = self.trails[i]
            if moving:
                tr.append((b.x, b.y))
                del tr[:-12]
            if b.kind != "FIRE":
                for j, (x, y) in enumerate(tr[:-1]):
                    k = (j + 1) / len(tr)
                    pygame.draw.circle(gl, dim(c, 0.30 * k), ((ox + x) / GS, (oy + y) / GS), R * k / GS)
            self.flash[i] *= math.exp(-dt * 11)
            bx, by = ox + b.x, oy + b.y
            pygame.draw.circle(gl, dim(c, 0.75), (bx / GS, by / GS), (R + 6) / GS)
            spr = self.sprites[i]
            sc.blit(spr, (bx - spr.get_width() / 2, by - spr.get_height() / 2))
            if b.poison:
                k = min(1, b.poison / 25)
                if moving and self.rng.random() < 0.15 + 0.6 * k:      # bulles de poison
                    q = self.rng.uniform(0, 2 * math.pi)
                    self.parts.append([b.x + math.cos(q) * R, b.y + math.sin(q) * R, self.rng.uniform(-40, 40),
                                       -self.rng.uniform(50, 170), 0.9, 0.9, (90, 255, 110), self.rng.uniform(4, 10)])
                pygame.draw.circle(sc, (90, 255, 110), (bx, by), R + 3, 3 + int(6 * k))
            if b.slow > 0:
                pygame.draw.circle(sc, (190, 240, 255), (bx, by), R + 3, 5)
            if self.flash[i] > 0.08:
                self.white.set_alpha(int(190 * self.flash[i]))
                sc.blit(self.white, (bx - spr.get_width() / 2, by - spr.get_height() / 2))
            if b.kind == "ICE":
                for j in range(b.shards()):
                    x, y, an = b.shard_pos(j)
                    x, y = ox + x, oy + y
                    ca, sa = math.cos(an + 0.5), math.sin(an + 0.5)
                    shape = [(30, 0), (4, 13), (-22, 0), (4, -13)]
                    pts = [(x + u * ca - v * sa, y + u * sa + v * ca) for u, v in shape]
                    pygame.draw.polygon(sc, (150, 225, 255), pts)
                    pygame.draw.polygon(sc, (235, 250, 255), [pts[0], pts[1], pts[2]])
                    pygame.draw.aalines(sc, (255, 255, 255), True, pts)
                    pygame.draw.polygon(gl, (60, 150, 210), [(p / GS, q / GS) for p, q in pts])

        for bo in self.bolts:
            bo[1] -= dt * 5
            if bo[1] > 0:
                pts = [(ox + x, oy + y) for x, y in bo[0]]
                pygame.draw.lines(sc, mix((60, 50, 10), (255, 255, 210), bo[1]), False, pts, int(4 + 8 * bo[1]))
                pygame.draw.lines(gl, dim((255, 224, 60), bo[1]), False, [(x / GS, y / GS) for x, y in pts], 4)
        self.bolts = [q for q in self.bolts if q[1] > 0]

        keep = []
        for p in self.parts:
            p[4] -= dt
            if p[4] <= 0:
                continue
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[2] *= 0.96
            p[3] *= 0.96
            k = p[4] / p[5]
            pos = (ox + p[0], oy + p[1])
            pygame.draw.circle(sc, dim(p[6], 0.3 + 0.7 * k), pos, max(1, p[7] * (0.3 + 0.7 * k)))
            if p[7] > 5:
                pygame.draw.circle(gl, dim(p[6], 0.6 * k), (pos[0] / GS, pos[1] / GS), 2)
            keep.append(p)
        self.parts = keep[-1400:]
        sc.set_clip(None)
        gl.set_clip(None)

        # murs
        wc = (255, 70, 90) if d.overtime else (150, 120, 255)
        rect = pygame.Rect(ox - 6, oy - 6, AS + 12, AS + 12)
        pygame.draw.rect(sc, mix(wc, (255, 255, 255), 0.5 * self.wall), rect, 7, 14)
        pygame.draw.rect(gl, dim(wc, 0.55 + 0.45 * self.wall), [v / GS for v in rect], 3)

        g = pygame.transform.gaussian_blur(gl, 6)
        sc.blit(pygame.transform.smoothscale(g, (W, H)), (0, 0), special_flags=ADD)

        for i, b in enumerate(d.balls):
            if i == dead:
                continue
            foe = d.balls[1 - i]
            bx, by = ox + b.x, oy + b.y
            # regard tourné vers l'ennemi
            a = math.atan2(foe.y - b.y, foe.x - b.x)
            hurt = self.flash[i] > 0.35 or b.hp <= 0
            for sx in (-1, 1):
                ex, ey = bx + sx * 23, by - 28
                if hurt:
                    pygame.draw.line(sc, (15, 10, 25), (ex - 11 * sx, ey - 9), (ex + 7 * sx, ey), 6)
                    pygame.draw.line(sc, (15, 10, 25), (ex + 7 * sx * -1 - 4 * sx, ey + 9), (ex + 7 * sx, ey), 6)
                else:
                    pygame.draw.aacircle(sc, (255, 255, 255), (ex, ey), 15)
                    pygame.draw.aacircle(sc, (15, 10, 25), (ex + math.cos(a) * 6, ey + math.sin(a) * 6), 8)
                    # sourcil fâché
                    pygame.draw.line(sc, (15, 10, 25), (ex + 15 * sx, ey - 20), (ex - 12 * sx, ey - 11), 6)
            put(sc, text(str(b.hp), 60, outline=4), bx, by + 26)

        for f in self.floats:
            f[2] += dt
            k = f[2] / 0.75
            if k < 1:
                s = text(f[3], int(f[5]), f[4], 5)
                s.set_alpha(int(255 * min(1, 2.2 * (1 - k))))
                put(sc, s, ox + f[0], oy + f[1] - 90 * k)
        self.floats = [f for f in self.floats if f[2] < 0.75]
        self.hud()

    def hud(self):
        d, sc = self.d, self.screen
        put(sc, text(self.title, 74, outline=6), W / 2, 235)
        for i, b in enumerate(d.balls):
            c = self.cols[i]
            self.shown[i] += (b.hp - self.shown[i]) * 0.07
            x0, w = (AX, 415) if i == 0 else (AX + AS - 415, 415)
            an = 0 if i == 0 else 1
            put(sc, text(self.names[i], 60, mix(c, (255, 255, 255), 0.15), 5), x0 if i == 0 else x0 + w, 350, an)
            put(sc, text(str(b.hp), 60, outline=5), x0 + w if i == 0 else x0, 350, 1 - an)
            pygame.draw.rect(sc, (32, 28, 50), (x0, 398, w, 38), border_radius=19)
            for val, col in ((self.shown[i], (255, 255, 255)), (b.hp, c)):
                ww = max(0, w * val / HP)
                if ww >= 4:
                    pygame.draw.rect(sc, col, (x0 if i == 0 else x0 + w - ww, 398, ww, 38), border_radius=19)
            # compétence et niveau
            y = AY + AS + 55
            foe = d.balls[1 - i]
            put(sc, text(FIGHTERS[b.kind]["skill"], 38, (205, 200, 230), 4), x0 if i == 0 else x0 + w, y, an)
            put(sc, text(b.stat(foe), 62, mix(c, (255, 255, 255), 0.2), 5), x0 if i == 0 else x0 + w, y + 58, an)
        put(sc, text("VS", 46, (205, 200, 230), 4), W / 2, 414)
        if d.overtime and not d.over:
            put(sc, text("x2 DAMAGE", 40, (255, 90, 100), 4), W / 2, 485)
            age = (d.frame - self.ot_frame) / FPS
            if age < 1.3:
                s = text("SUDDEN DEATH", 112, (255, 80, 95), 9)
                put(sc, pygame.transform.smoothscale_by(s, 1 + 0.7 * math.exp(-age * 12)), W / 2, AY + AS / 2)
        if d.over:
            age = (d.frame - d.over[0]) / FPS - 0.45
            if age > 0:
                w = d.over[1]
                k = 1 + 0.8 * math.exp(-age * 11)
                veil = pygame.Surface((AS, AS))                         # assombrit l'arène sous le texte
                veil.set_alpha(int(165 * min(1, age * 4)))
                sc.blit(veil, (AX, AY))
                s = text(f"{self.names[w]} WINS!", 140, mix(self.cols[w], (255, 255, 255), 0.25), 10)
                k *= min(1, (AS - 60) / s.get_width())
                put(sc, pygame.transform.smoothscale_by(s, k), W / 2, AY + AS * 0.40)
                put(sc, text(f"with {d.balls[w].hp} HP left", 56, outline=6), W / 2, AY + AS * 0.40 + 110)
                if age > 0.8:
                    put(sc, text("Who should fight next?", 60, outline=6), W / 2, AY + AS * 0.40 + 235)


def render(a, b, seed, title, out, preview=False, stills=None, short=False):
    probe = run(a, b, seed, short)
    if not probe.over:
        sys.exit("Ce duel ne se termine pas.")
    n_frames = probe.frame + int(probe.hold * FPS)
    total = n_frames / FPS
    d = Duel(a, b, seed, short)
    rd = Renderer(d, a, b, title)
    if stills:                                   # contrôle : quelques images seulement
        want = {int(s * FPS) for s in stills}
        for f in range(max(want) + 1):
            d.step()
            rd.draw()
            if f in want:
                pygame.image.save(rd.screen, f"{out}_{f / FPS:05.1f}.png")
        return
    wav = os.path.join(tempfile.mkdtemp(), "audio.wav")
    build_audio(probe, total, wav)
    print(f"{a} vs {b}, graine {seed} : {total:.1f} s, gagnant {(a, b)[probe.over[1]]}", flush=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast" if preview else "medium",
         "-crf", "24" if preview else "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for f in range(n_frames):
        d.step()
        rd.draw()
        ff.stdin.write(pygame.image.tobytes(rd.screen, "RGB"))
        if f % 600 == 0:
            print(f"  image {f}/{n_frames}", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg a échoué.")
    print("Vidéo écrite :", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", nargs="?", default="FIRE", type=str.upper, choices=list(FIGHTERS))
    ap.add_argument("b", nargs="?", default="ICE", type=str.upper, choices=list(FIGHTERS))
    ap.add_argument("--seed", type=int, help="duel précis (sinon recherche du plus serré)")
    ap.add_argument("--start", type=int, default=0, help="première graine testée")
    ap.add_argument("--tries", type=int, default=300, help="nombre de duels simulés par la recherche")
    ap.add_argument("--min", type=float, help="durée minimale (s), 61.5 par défaut pour la monétisation, 36 avec --short")
    ap.add_argument("--max", type=float, help="durée maximale (s), 80 par défaut, 43 avec --short")
    ap.add_argument("--short", action="store_true", help="version d'environ 40 s qui démarre par un gros choc")
    ap.add_argument("--title", default="Who wins this fight?")
    ap.add_argument("--out", help="fichier de sortie")
    ap.add_argument("--preview", action="store_true", help="encodage rapide")
    ap.add_argument("--stills", type=float, nargs="+", help="exporte seulement ces instants en PNG")
    ap.add_argument("--balance", action="store_true", help="affiche les taux de victoire")
    o = ap.parse_args()
    if o.balance:
        return balance()
    if o.a == o.b:
        sys.exit("Choisis deux combattants différents.")
    lo, hi = (36, 43) if o.short else (61.5, 80)
    o.min, o.max = o.min or lo, o.max or hi
    if o.seed is None:
        o.seed = find_seed(o.a, o.b, o.min, o.max, o.start, o.tries, o.short)
    render(o.a, o.b, o.seed, o.title, o.out or f"{o.a.lower()}_vs_{o.b.lower()}{'_short' if o.short else ''}.mp4",
           o.preview, o.stills, o.short)


if __name__ == "__main__":
    main()
