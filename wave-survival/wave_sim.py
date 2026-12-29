"""
Règles du jeu de la série « How many waves can it survive? » : vagues, ennemis, billes.
Aucun dessin ici. Pour ajouter une bille : écrire une classe Power (voir plus bas)
et l'ajouter à BALLS, puis son dessin (facultatif) dans wave_survival.py.
"""
import hashlib
import math
import random

import numpy as np

FPS = 60
SUB = 2
AW, AH = 960, 1000                 # arène
HERO_SPEED = 600.0
HERO_R = 60.0
BUMP = 2.0                         # dégâts d'un choc de la bille sur un ennemi
BOSS_HEART = 30                    # vie rendue quand un boss tombe
END_HOLD = 6.6                     # secondes après la défaite
SEASON = 1

# rayon, vie, vitesse, dégâts, masse
ENEMIES = {
    "small":  dict(r=33, hp=2.0, sp=265, dmg=1.4, m=0.5),
    "fast":   dict(r=28, hp=1.6, sp=420, dmg=1.4, m=0.35),
    "armor":  dict(r=50, hp=8.0, sp=205, dmg=2.8, m=1.5),
    "bomb":   dict(r=37, hp=3.0, sp=270, dmg=3, m=0.6),
    "boss":   dict(r=104, hp=34.0, sp=220, dmg=6, m=9.0),
}
BLAST_R, BLAST_DMG, BLAST_FOES = 165, 4, 6.0

# les mêmes vagues pour toutes les billes, dans le même ordre, aux mêmes endroits
WAVES = [
    dict(small=6),
    dict(small=14),
    dict(small=8, fast=8),
    dict(small=12, armor=3),
    dict(boss=1, small=8),
    dict(fast=18, small=6),
    dict(small=14, bomb=6),
    dict(armor=6, fast=10),
    dict(small=20, bomb=6, armor=3),
    dict(boss=1, fast=12),
    dict(small=22, fast=10, bomb=5),
    dict(armor=10, bomb=8),
    dict(fast=30, small=6),
    dict(small=22, armor=8, bomb=8),
    dict(boss=2, small=12),
]


def wave_def(w):
    if w <= len(WAVES):
        return WAVES[w - 1]
    k = w - len(WAVES)
    if w % 5 == 0:
        return dict(boss=1 + k // 5, fast=10 + k, armor=4 + k // 2)
    return dict(small=20 + 2 * k, fast=12 + k, armor=6 + k, bomb=6 + k // 2)


def hp_scale(w):
    return 1 + 0.08 * (w - 1) + 0.012 * max(0, w - 8) ** 2


def sp_scale(w):
    return min(1.6, 1 + 0.02 * (w - 1))


def dmg_scale(w):
    return 1 + 0.045 * (w - 1)


def wave_limit(w):
    return 10.0 if w % 5 == 0 else 6.5      # la vague suivante arrive même si celle-ci n'est pas finie


def rules_id():
    """Empreinte des règles communes : change si on touche aux vagues ou aux ennemis."""
    s = repr((SEASON, AW, AH, HERO_SPEED, BUMP, BOSS_HEART, ENEMIES, BLAST_R, BLAST_DMG, BLAST_FOES,
              [(sorted(wave_def(w).items()), round(hp_scale(w), 4), round(sp_scale(w), 4),
                round(dmg_scale(w), 4), wave_limit(w)) for w in range(1, 41)]))
    return hashlib.sha1(s.encode()).hexdigest()[:10]


class Enemy:
    __slots__ = ("kind", "x", "y", "vx", "vy", "r", "hp", "hp0", "sp", "dmg", "m", "age", "cool", "burn",
                 "slow", "flash", "dash", "wave", "dead", "ang", "id")


# ---------------------------------------------------------------- pouvoirs
class Power:
    """Une bille = une classe. Seules les méthodes utiles sont à redéfinir."""
    name, label, col = "BALL", "NO POWER", (255, 255, 255)
    hp, r, speed, bump = 100, HERO_R, HERO_SPEED, BUMP

    def start(self, g): pass
    def wave(self, g): pass                       # nouvelle vague : la bille progresse
    def update(self, g, h): pass                  # une fois par image
    def contact(self, g, e): return False         # True = le choc ne fait pas mal à la bille
    def kill(self, g, e): pass
    def stat(self, g): return ""


class Blaze(Power):
    name, label, col = "BLAZE", "FIRE TRAIL", (255, 112, 36)
    hp = 80

    def life(self, g):
        return min(3.2, 1.25 + 0.09 * (g.wave - 1))

    def dps(self, g):
        return 5.0 + 0.55 * (g.wave - 1)

    def start(self, g):
        self.fl = []                              # [x, y, âge, vie]
        self.drop = 0.0
        sp = math.hypot(g.vx, g.vy)
        for i in range(48, 0, -1):                # la traînée existe déjà à la première image
            t = i * 0.025
            x, y = g.x - g.vx / sp * self.speed * t, g.y - g.vy / sp * self.speed * t
            if 0 < x < AW and 0 < y < AH:
                self.fl.append([x, y, t, self.life(g)])

    def update(self, g, h):
        self.drop += h
        while self.drop >= 0.025:
            self.drop -= 0.025
            self.fl.append([g.x, g.y, 0.0, self.life(g)])
        for f in self.fl:
            f[2] += h
        self.fl = [f for f in self.fl if f[2] < f[3]]
        if g.foes and self.fl:
            F = np.array(self.fl)
            E = np.array([(e.x, e.y, e.r) for e in g.foes])
            d2 = (E[:, None, 0] - F[None, :, 0]) ** 2 + (E[:, None, 1] - F[None, :, 1]) ** 2
            for e, hit in zip(g.foes, (d2 < (E[:, None, 2] * 0.8 + 26) ** 2).any(1)):
                if hit:
                    if e.burn <= 0:
                        g.ev("ignite", x=e.x, y=e.y)
                    e.burn = 0.7
        for e in list(g.foes):
            if e.burn > 0:
                e.burn -= h
                g.hurt(e, self.dps(g) * h, "burn")

    def stat(self, g):
        return f"{self.life(g):.1f}s"


class Frost(Power):
    name, label, col = "FROST", "ICE AURA", (90, 205, 255)

    def rad(self, g):
        return min(330, 215 + 8 * g.wave)

    def update(self, g, h):
        for e in list(g.foes):
            if math.hypot(e.x - g.x, e.y - g.y) < self.rad(g) + e.r:
                e.slow = 0.35
                g.hurt(e, (1.4 + 0.42 * g.wave) * h, "ice")

    def contact(self, g, e):
        g.hurt(e, 1.0 + 0.25 * g.wave, "ice")

    def stat(self, g):
        return f"{self.rad(g) / 100:.1f}m"


class Volt(Power):
    name, label, col = "VOLT", "CHAIN ZAP", (255, 226, 60)

    def jumps(self, g):
        return min(12, 3 + g.wave // 2)

    def start(self, g):
        self.charge = 0.7

    def update(self, g, h):
        self.charge = min(1.0, self.charge + h / 1.15)
        if self.charge < 1:
            return
        x, y, pts, left = g.x, g.y, [(g.x, g.y)], [e for e in g.foes if e.age > 0.3]
        reach = 430
        for _ in range(self.jumps(g)):
            left = [e for e in left if math.hypot(e.x - x, e.y - y) < reach + e.r]
            if not left:
                break
            e = min(left, key=lambda q: math.hypot(q.x - x, q.y - y))
            left.remove(e)
            x, y, reach = e.x, e.y, 330
            pts.append((x, y))
            g.hurt(e, 3.2 + 0.55 * g.wave, "bolt")
        if len(pts) > 1:
            self.charge = 0.0
            g.ev("bolt", pts=pts)

    def stat(self, g):
        return f"x{self.jumps(g)}"


class Magnet(Power):
    name, label, col = "MAGNET", "PULL + BOOM", (255, 70, 110)

    def start(self, g):
        self.t = 1.2

    def update(self, g, h):
        self.t += h
        if self.t > 1.7:                          # attire
            for e in g.foes:
                dx, dy = g.x - e.x, g.y - e.y
                d = math.hypot(dx, dy) or 1
                if d < 480:
                    e.vx += dx / d * 2100 * h / e.m ** 0.5
                    e.vy += dy / d * 2100 * h / e.m ** 0.5
        if self.t > 2.5:
            self.t = 0.0
            g.ev("boom", x=g.x, y=g.y, r=self.rad(g))
            for e in list(g.foes):
                d = math.hypot(e.x - g.x, e.y - g.y)
                if d < self.rad(g) + e.r:
                    g.push(e, 700)
                    g.hurt(e, 4.5 + 0.6 * g.wave, "boom")

    def contact(self, g, e):
        return self.t > 1.7 and e.kind != "boss" and g.rng.random() < 0.5

    def rad(self, g):
        return min(330, 220 + 6 * g.wave)

    def stat(self, g):
        return f"{self.rad(g) / 100:.1f}m"


class Vampire(Power):
    name, label, col = "VAMPIRE", "LIFE STEAL", (225, 30, 70)

    def steal(self, g):
        return 0.7 + 0.03 * g.wave

    def contact(self, g, e):
        g.hurt(e, 0.6 * g.wave, "bite")

    def kill(self, g, e):
        g.heal(self.steal(g) * (6 if e.kind == "boss" else 1))

    def stat(self, g):
        return f"+{self.steal(g):.1f}"


class Mirror(Power):
    name, label, col = "MIRROR", "CLONES", (190, 200, 255)

    def start(self, g):
        self.clones = []                          # [x, y, vx, vy, vie, délai]
        self.n = 0

    def kill(self, g, e):
        self.n += 1
        if self.n % 10 == 0 and len(self.clones) < 8:
            a = g.rng.uniform(0, 2 * math.pi)
            self.clones.append([g.x, g.y, math.cos(a) * 640, math.sin(a) * 640, 12, 0.0])
            g.ev("clone", x=g.x, y=g.y)

    def update(self, g, h):
        for c in self.clones:
            c[5] -= h
            for q, lim in ((0, AW), (1, AH)):
                c[q] += c[q + 2] * h
                if c[q] < 40 or c[q] > lim - 40:
                    c[q] = min(max(c[q], 40), lim - 40)
                    c[q + 2] = abs(c[q + 2]) * (1 if c[q] < lim / 2 else -1)
            if c[5] <= 0:
                for e in g.foes:
                    d = math.hypot(e.x - c[0], e.y - c[1])
                    if d < 40 + e.r:
                        c[5] = 0.12
                        c[4] -= 3 if e.kind == "boss" else 1
                        nx, ny = (c[0] - e.x) / (d or 1), (c[1] - e.y) / (d or 1)
                        c[2], c[3] = nx * 640, ny * 640
                        g.hurt(e, 2.5 + 0.3 * g.wave, "bump")
                        break
        self.clones = [c for c in self.clones if c[4] > 0]

    def stat(self, g):
        return f"x{len(self.clones)}"


class Tank(Power):
    name, label, col = "TANK", "HEAVY ARMOR", (120, 200, 90)
    hp, r, speed, bump = 210, 86.0, 400.0, 3.5

    def contact(self, g, e):
        g.hurt(e, 0.35 * g.wave, "bump")

    def stat(self, g):
        return "210 HP"


class BlackHole(Power):
    name, label, col = "BLACK HOLE", "EAT + GROW", (150, 80, 255)
    hp = 90

    def start(self, g):
        g.r = 48.0

    def contact(self, g, e):
        if e.kind != "boss" and e.r < g.r * 0.72 and g.rng.random() < 0.86:
            g.ev("eat", x=e.x, y=e.y)
            g.hurt(e, 999, "eat")
            return True
        g.hurt(e, g.r / 22, "bump")
        return False

    def kill(self, g, e):
        g.r = min(150.0, g.r + 0.9)

    def stat(self, g):
        return f"x{g.r / 48:.1f}"


class Blade(Power):
    name, label, col = "BLADE", "BLADES", (235, 240, 250)
    hp = 70

    def start(self, g):
        self.a = 0.0
        self.cd = {}

    def n(self, g):
        return min(12, 1 + g.wave)

    def pos(self, g):
        for j in range(self.n(g)):
            a = self.a + j * 2 * math.pi / self.n(g)
            yield g.x + math.cos(a) * (g.r + 62), g.y + math.sin(a) * (g.r + 62), a

    def update(self, g, h):
        self.a += 4.2 * h
        for x, y, _ in self.pos(g):
            for e in list(g.foes):
                if math.hypot(e.x - x, e.y - y) < e.r + 30 and g.t - self.cd.get(e.id, -9) > 0.2:
                    self.cd[e.id] = g.t
                    g.hurt(e, 1.7 + 0.16 * g.wave, "blade")

    def stat(self, g):
        return f"x{self.n(g)}"


class Lucky(Power):
    name, label, col = "LUCKY", "RANDOM POWER", (70, 235, 120)
    POOL = (Blaze, Frost, Volt, Magnet, Vampire, Blade)

    def start(self, g):
        self.p = Blaze()
        self.wave(g)

    def wave(self, g):
        cls = g.rng.choice([c for c in self.POOL if not isinstance(self.p, c)])
        self.p = cls()
        self.p.start(g)
        self.label = cls.name

    def update(self, g, h): self.p.update(g, h)
    def contact(self, g, e): return self.p.contact(g, e)
    def kill(self, g, e): self.p.kill(g, e)
    def stat(self, g): return self.p.stat(g)


BALLS = {c.name: c for c in (Blaze, Frost, Volt, Magnet, Vampire, Mirror, Tank, BlackHole, Blade, Lucky)}


# ---------------------------------------------------------------- partie
class Game:
    """Partie déterministe, avancée image par image. `seed` ne change que l'angle de départ et les rebonds."""

    def __init__(self, ball, seed):
        self.power = BALLS[ball]()
        self.rng = random.Random(f"s{SEASON}-{ball}-{seed}")
        p = self.power
        self.r, self.hp, self.hp0 = p.r, float(p.hp), float(p.hp)
        self.x, self.y = AW * 0.50, AH * 0.56
        a = -0.75 + self.rng.uniform(-0.10, 0.10)
        self.vx, self.vy = math.cos(a) * p.speed, math.sin(a) * p.speed
        self.t, self.frame, self.freeze = 0.0, 0, 0
        self.wave, self.kills = 0, 0
        self.foes, self.queue = [], []
        self.events, self.history = [], []
        self.safe = 0.0
        self.over = None                          # image de la défaite
        self.clear_t = None
        self.uid = 0
        self.wave_frames = []
        self.wave = 1
        p.start(self)
        self.next_wave(first=True)

    def ev(self, kind, **d):
        self.events.append((self.frame, kind, d))

    def next_wave(self, first=False):
        if not first:
            self.wave += 1
            self.power.wave(self)
        self.wt = 0.0
        self.clear_t = None
        w, rg = self.wave, random.Random(f"season{SEASON}-wave{self.wave}")
        kinds = [k for k, n in wave_def(w).items() for _ in range(n)]
        bosses = [k for k in kinds if k == "boss"]
        rest = [k for k in kinds if k != "boss"]
        rg.shuffle(rest)
        gap = min(0.14, 2.4 / len(kinds))
        if first:                                 # vague 1 : déjà autour de la bille
            spots = [(0.655, 0.41), (0.36, 0.66), (0.24, 0.80), (0.80, 0.72), (0.22, 0.30), (0.52, 0.16)]
            for k, (u, v) in zip(rest, spots):
                self.spawn(k, u * AW, v * AH, 9.0)
        else:
            for i, k in enumerate(bosses + rest):
                side, u = rg.randrange(4), rg.uniform(0.08, 0.92)
                r = ENEMIES[k]["r"]
                x, y = [(u * AW, r), (AW - r, u * AH), (u * AW, AH - r), (r, u * AH)][side]
                self.queue.append((i * gap, k, x, y))
        self.wave_frames.append(self.frame)
        self.ev("wave", w=w, kinds=list(wave_def(w)))

    def spawn(self, kind, x, y, age=0.0):
        d, w, e = ENEMIES[kind], self.wave, Enemy()
        self.uid += 1
        e.kind, e.x, e.y, e.vx, e.vy, e.r = kind, x, y, 0.0, 0.0, d["r"]
        e.hp = e.hp0 = d["hp"] * hp_scale(w)
        e.sp, e.dmg, e.m = d["sp"] * sp_scale(w), d["dmg"] * dmg_scale(w), d["m"]
        e.age, e.cool, e.burn, e.slow, e.flash, e.dash = age, 0.0, 0.0, 0.0, 0.0, 0.0
        e.wave, e.dead, e.ang, e.id = w, False, 0.0, self.uid
        self.foes.append(e)
        if age == 0:
            self.ev("spawn", x=x, y=y, k=kind)

    def push(self, e, v):
        dx, dy = e.x - self.x, e.y - self.y
        d = math.hypot(dx, dy) or 1
        k = v / max(0.6, e.m ** 0.7)
        e.vx, e.vy = dx / d * k, dy / d * k

    def heal(self, n):
        if self.over is None and self.hp > 0:
            n = min(n, self.hp0 - self.hp)
            if n > 0:
                self.hp += n
                self.ev("heal", n=n, x=self.x, y=self.y)

    def hurt(self, e, dmg, how):
        if e.dead or self.over is not None:
            return
        e.hp -= dmg
        if how != "burn" and how != "ice":
            e.flash = 1.0
        if e.hp <= 0:
            e.dead = True
            self.kills += 1
            self.ev("kill", x=e.x, y=e.y, k=e.kind, r=e.r, how=how, n=self.kills)
            self.power.kill(self, e)
            if e.kind == "bomb":
                self.blast(e)
            if e.kind == "boss":
                self.freeze = 14
                self.heal(BOSS_HEART)

    def blast(self, b):
        self.ev("blast", x=b.x, y=b.y, r=BLAST_R)
        for e in list(self.foes):
            if not e.dead and math.hypot(e.x - b.x, e.y - b.y) < BLAST_R + e.r:
                self.hurt(e, BLAST_FOES * hp_scale(self.wave), "blast")
        if math.hypot(self.x - b.x, self.y - b.y) < BLAST_R + self.r * 0.6:
            self.damage(BLAST_DMG * dmg_scale(b.wave), b.x, b.y, "blast")

    def damage(self, n, x, y, how):
        if self.over is not None:
            return
        self.hp -= n
        self.ev("hurt", n=n, x=x, y=y, how=how, hp=max(0, self.hp))
        if n >= 10:
            self.freeze = max(self.freeze, 3)
        if self.hp <= 0:
            self.hp = 0
            self.over = self.frame
            self.freeze = 22
            self.ev("ko", x=self.x, y=self.y)

    def step(self):
        self.frame += 1
        if self.freeze > 0:
            self.freeze -= 1
        else:
            h = 1 / FPS * (0.45 if self.over is not None else 1)
            for _ in range(SUB):
                self._move(h / SUB)
            self._frame(h)
        self.history.append((self.hp, len(self.foes)))

    def _move(self, h):
        self.t += h
        p, alive = self.power, self.over is None
        if alive:
            self.safe -= h
            sp = math.hypot(self.vx, self.vy) or 1
            k = 1 + (p.speed / sp - 1) * min(1, h * 6)
            self.vx *= k
            self.vy *= k
            self.x += self.vx * h
            self.y += self.vy * h
            for ax, v, lim in (("x", "vx", AW), ("y", "vy", AH)):
                q, vel = getattr(self, ax), getattr(self, v)
                if q < self.r or q > lim - self.r:
                    setattr(self, ax, min(max(q, self.r), lim - self.r))
                    if (q < self.r) == (vel < 0):
                        setattr(self, v, -vel)
                        a = self.rng.uniform(-0.22, 0.22)
                        c, s = math.cos(a), math.sin(a)
                        self.vx, self.vy = self.vx * c - self.vy * s, self.vx * s + self.vy * c
                        self.ev("wall", x=self.x, y=self.y)
        for e in self.foes:
            e.age += h
            e.cool -= h
            dx, dy = self.x - e.x, self.y - e.y
            d = math.hypot(dx, dy) or 1
            f = 1.0
            if e.slow > 0:
                e.slow -= h
                f = 0.42 if e.kind != "boss" else 0.7
            want = e.sp
            if e.kind == "boss":                  # le boss recule un instant puis charge
                e.dash += h
                if e.dash > 3.0:
                    e.dash = 0.0
                want = -60 if 2.0 < e.dash < 2.35 else e.sp * 3.1 if e.dash >= 2.35 else e.sp
            if not alive:                         # la bille est tombée : ils se dispersent
                want = -90
            acc = min(1, h * (3.2 if e.kind != "boss" else 5))
            e.vx += (dx / d * want - e.vx) * acc
            e.vy += (dy / d * want - e.vy) * acc
            e.x += e.vx * h * f
            e.y += e.vy * h * f
            if e.x < e.r: e.x, e.vx = e.r, abs(e.vx) * 0.6
            elif e.x > AW - e.r: e.x, e.vx = AW - e.r, -abs(e.vx) * 0.6
            if e.y < e.r: e.y, e.vy = e.r, abs(e.vy) * 0.6
            elif e.y > AH - e.r: e.y, e.vy = AH - e.r, -abs(e.vy) * 0.6
            if alive and self.over is None and e.cool <= 0 and e.age > 0.35 and not e.dead:
                dx, dy = self.x - e.x, self.y - e.y
                d = math.hypot(dx, dy) or 1
                if d < self.r + e.r:
                    self._contact(e, dx / d, dy / d)
        self.foes = [e for e in self.foes if not e.dead]

    def _contact(self, e, nx, ny):
        e.cool = 0.55
        self.ev("clash", x=e.x + nx * e.r, y=e.y + ny * e.r, k=e.kind)
        spared = self.power.contact(self, e)
        self.push(e, 520)
        if e.m > 1:                               # les lourds dévient la bille
            vn = self.vx * nx + self.vy * ny
            if vn < 0:
                self.vx -= 1.8 * vn * nx
                self.vy -= 1.8 * vn * ny
        if e.kind == "bomb":
            self.hurt(e, 999, "bump")
            return
        self.hurt(e, self.power.bump, "bump")
        # un ennemi tué net par le choc ne blesse pas
        if not spared and not e.dead and self.safe <= 0:
            self.safe = 0.10
            self.damage(e.dmg, e.x + nx * e.r, e.y + ny * e.r, e.kind)

    def _frame(self, h):
        if self.over is not None:
            for e in self.foes:
                e.burn -= h
            return
        self.wt += h
        while self.queue and self.queue[0][0] <= self.wt:
            _, k, x, y = self.queue.pop(0)
            self.spawn(k, x, y)
        for e in self.foes:
            e.flash *= 0.8
        self.power.update(self, h)
        self.foes = [e for e in self.foes if not e.dead]
        # les ennemis ne se superposent pas
        if len(self.foes) > 1:
            P = np.array([(e.x, e.y, e.r, e.m) for e in self.foes])
            dx, dy = P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]
            d = np.hypot(dx, dy) + 1e-6
            pen = np.clip(P[:, None, 2] + P[None, :, 2] - d, 0, None) * 0.35
            np.fill_diagonal(pen, 0)
            share = P[None, :, 3] / (P[:, None, 3] + P[None, :, 3])
            mx, my = (dx / d * pen * share).sum(1), (dy / d * pen * share).sum(1)
            for e, a, b in zip(self.foes, mx, my):
                e.x += float(a)
                e.y += float(b)
        if self.over is not None:
            return
        if not self.queue and not self.foes:
            self.clear_t = (self.clear_t or 0) + h
            if self.clear_t > 0.55:
                self.next_wave()
        elif self.wt > wave_limit(self.wave) and not self.queue:
            self.next_wave()


def play(ball, seed, max_t=240):
    g = Game(ball, seed)
    while g.over is None and g.frame < max_t * FPS:
        g.step()
    return g


def score_job(a):
    g = play(*a)
    return g.wave, g.kills, g.frame / FPS, a[1]
