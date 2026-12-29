#!/usr/bin/env python3
"""
Double Drop v2 : vidéo TikTok verticale (1080x1920, 60 images/s) qui boucle.

Une balle traverse des barrières et en casse deux fois plus à chaque rebond :
32, 64, 128... La vidéo commence en pleine casse, monte en puissance à chaque
palier et se termine exactement là où elle commence (image et son), sans écran
de fin. Chaque image est une fonction pure du temps : on peut donc exporter
n'importe quelle image sans calculer les précédentes.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
Police      : ../fonts/inter/Inter-ExtraBold.otf (fournie dans le dépôt)

Exemples :
    python double_drop_v2.py                                # vidéo finale : double_drop_v2.mp4
    python double_drop_v2.py --frames 0,0.3,1,3,slam,last   # images PNG, sans ffmpeg
    python double_drop_v2.py --wav son.wav                  # son seul en WAV, sans ffmpeg
    python double_drop_v2.py --preview --out essai.mp4      # encodage rapide
    python double_drop_v2.py --seed 7 --out autre.mp4       # autre trajectoire, autre tonalité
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

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
BOX_L, BOX_R, BOX_T, BOX_B = 130, 930, 610, 1650      # le cadre
BW, BH = BOX_R - BOX_L, BOX_B - BOX_T
CX = (BOX_L + BOX_R) / 2
SURF_Y = 1020                    # hauteur à l'écran de la première barrière intacte
BALL_R = 28
INSET = 10                       # marge entre les barrières et le cadre
DUTY = 0.45                      # épaisseur d'une barrière, en fraction de l'écart
WAKE = 0.30                      # temps que met une barrière cassée à s'ouvrir
LAG_PX = 150                     # retard maximal de la caméra sur la balle
GRAV = 1700.0

TIERS = [32, 64, 128, 256, 512, 1024, 2048, 4096]     # barrières cassées à chaque palier
NT = len(TIERS)
PLOW_BEATS = [4, 5, 6, 8, 10, 13, 17, 24]             # durée de chaque traversée, en temps
AIR_BEATS, SLOW_BEATS, LOOP_BEATS = 2, 3, 3           # rebond normal, ralenti avant le dernier, retour au début
CUT_BEATS = 0.75                 # la vidéo commence en pleine casse, 0,08 s avant une barrière lourde
REFILL_BEATS = 1.0               # le cadre se remplit un temps après l'impact final
SPACING = [44, 36, 27, 20, 14, 9.5, 6.5, 4.6]         # écart entre barrières (px) : la vue recule à chaque palier
BURST_PX = [200, 220, 240, 260, 280, 300, 330, 1300]  # épaisseur cassée d'un coup à l'atterrissage
BOUNCE_H = [200, 205, 210, 220, 230, 240, 330, 300]   # hauteur du rebond qui suit chaque palier
TIER_HUE = [0.50, 0.58, 0.68, 0.78, 0.88, 0.97, 0.06, 0.125]   # du froid au chaud, or pour le dernier
TIER_SAT = [0.72, 0.70, 0.60, 0.62, 0.68, 0.72, 0.72, 0.66]
NUM_SIZE = [150, 162, 174, 186, 198, 212, 226, 240]   # le compteur grossit à chaque palier
PART_PER_BAR = [11, 8.5, 6.5, 5, 4.2, 3.8, 3.8, 4.6]   # débris par barrière
SHARD_P = [0.50, 0.45, 0.40, 0.33, 0.26, 0.20, 0.15, 0.12]

# zones couvertes par l'interface de TikTok : aucun texte important dedans
SAFE_TOP, SAFE_BOTTOM, SAFE_RIGHT = 150, 400, 140

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
FILL = (5, 4, 14)
GOLD = (255, 215, 90)
HOT = (255, 244, 214)
FRAME_COL = (225, 225, 245)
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


TIER_RGB = [hsv(h, s) for h, s in zip(TIER_HUE, TIER_SAT)]


def mix(a, b, q):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * q


def smooth(x, e0, e1):
    q = np.clip((x - e0) / (e1 - e0), 0, 1)
    return q * q * (3 - 2 * q)


# ---------------------------------------------------------------- chronologie
class Timeline:
    """Tout le mouvement est calculé d'avance, et tout est cyclique : l'instant D
    est l'instant 0. Le temps « tau » part du premier impact (palier 32) ; la
    vidéo commence à tau = cut, en pleine casse."""

    def __init__(self, seed=0, duration=33.6):
        self.seed = seed
        self.nf = int(round(duration * FPS))
        self.D = D = self.nf / FPS
        nbeats = sum(PLOW_BEATS) + (NT - 2) * AIR_BEATS + SLOW_BEATS + LOOP_BEATS
        self.beat = b = D / nbeats
        self.cut = CUT_BEATS * b
        rng = np.random.default_rng(1000 + seed)
        land, T, bounce, air = [], [], [], []
        t = 0.0
        for k in range(NT):
            land.append(t)
            T.append(PLOW_BEATS[k] * b)
            t += T[k]
            bounce.append(t)
            air.append((AIR_BEATS if k < NT - 2 else SLOW_BEATS if k == NT - 2 else LOOP_BEATS) * b)
            t += air[k]
        self.land, self.T, self.bounce, self.air = np.array(land), np.array(T), np.array(bounce), np.array(air)
        self.first = np.concatenate([[0], np.cumsum(TIERS)]).astype(int)
        self.total = int(self.first[-1])
        self.k_of = np.repeat(np.arange(NT), TIERS)
        self.refill = self.bounce[-1] + REFILL_BEATS * b
        self.slam = self.land[-1]
        self.burst = [BURST_PX[k] / (SPACING[k] * TIERS[k]) for k in range(NT)]
        u = np.linspace(0, 1, 8001)
        self.break_t = np.concatenate([
            self.land[k] + self.T[k] * np.interp(np.arange(TIERS[k]) / TIERS[k], self.profile(k, u), u)
            for k in range(NT)])
        self._warp()
        self._ball_x(rng)
        self._heavy()
        self._bars()
        self._camera()
        self._events()
        self._particles(rng)
        self._per_frame(rng)

    def profile(self, k, u):
        """part du palier k déjà cassée : gros choc à l'atterrissage, puis accélération"""
        a, eps = self.burst[k], 0.03 / self.T[k]
        e = (1 - np.exp(-np.asarray(u) / eps)) / (1 - math.exp(-1 / eps))
        return a * e + (1 - a) * (0.5 * u + 0.5 * u * u)

    # --- temps simulé : ralenti très court juste avant le dernier palier
    def _warp(self):
        g = 240
        self.gt = np.arange(self.nf * g // FPS + 1) / g
        x = (self.gt - self.bounce[NT - 2]) / self.air[NT - 2]
        ts = 1 - 0.93 * smooth(x, 0.27, 0.36) + 1.63 * smooth(x, 0.80, 0.88)
        self.ts = np.where((x >= 0) & (x < 1), ts, 1.0)
        self.Sg = np.concatenate([[0], np.cumsum(self.ts[:-1]) / g])
        self.S_total = float(self.Sg[-1])

    def S(self, tau):
        return np.interp(tau, self.gt, self.Sg)

    def tscale(self, tau):
        return np.interp(tau, self.gt, self.ts)

    # --- trajectoire horizontale : rebonds sur les murs, exactement périodique
    def _ball_x(self, rng):
        g = 240
        lo, hi = BOX_L + INSET + BALL_R + 4, BOX_R - INSET - BALL_R - 4
        Lw = hi - lo
        seg = np.searchsorted(self.bounce, self.gt[:-1], "right") % NT
        for flips in (True, False):
            v = 240 + 45 * np.arange(NT) + rng.uniform(-40, 60, NT)
            sgn = np.cumprod(np.where(rng.random(NT) < 0.35, -1.0, 1.0)) if flips else np.ones(NT)
            dx = (v * sgn)[seg] * self.ts[:-1] / g
            if abs(dx.sum()) > 1.5 * Lw:
                break
        tot = dx.sum()
        dx *= round(tot / (2 * Lw)) * 2 * Lw / tot          # retour exact au point de départ
        z = rng.uniform(0.3, 0.7) * Lw + np.concatenate([[0], np.cumsum(dx)])
        w = np.mod(z, 2 * Lw)
        self.xg = lo + np.where(w <= Lw, w, 2 * Lw - w)
        cross = np.nonzero(np.floor(z[1:] / Lw) != np.floor(z[:-1] / Lw))[0]
        self.wall_hits = self.gt[cross + 1]
        self.break_x = self.x(self.break_t)

    def x(self, tau):
        return np.interp(np.mod(tau, self.D), self.gt, self.xg)

    # --- barrières lourdes : une sur chaque temps, pour qu'il y ait toujours un impact
    def _heavy(self):
        self.heavy, self.heavy_lvl = [], np.zeros(self.total, int)
        for k in range(NT):
            m = 1.0
            while m < PLOW_BEATS[k] - 0.01:
                t = self.land[k] + m * self.beat
                i = int(np.clip(np.searchsorted(self.break_t, t), self.first[k], self.first[k + 1] - 1))
                whole = abs(m - round(m)) < 1e-6
                lvl = 2 if whole and int(round(m)) % 2 == 1 else 1
                self.heavy.append((float(self.break_t[i]), i, k, lvl))
                self.heavy_lvl[i] = lvl
                m += 0.5 if (k >= NT - 2 and m >= PLOW_BEATS[k] - 8) else 1.0      # roulement sur la fin

    # --- couleur et épaisseur de chaque barrière, avec leur intégrale (pour le flou de mouvement exact)
    def _bars(self):
        rgb = np.zeros((self.total, 3))
        for k in range(NT):
            j = np.arange(TIERS[k])
            per = max(8, TIERS[k] // 4)
            hue = TIER_HUE[k] + 0.028 * np.sin(2 * np.pi * j / per)
            val = np.where(j % 2 == 0, 1.0, 0.9) * (0.80 + 0.20 * np.cos(2 * np.pi * j / 16))
            if k >= 4:                            # paliers rapides : larges bandes, visibles malgré le flou
                val = val * (0.72 + 0.28 * np.cos(2 * np.pi * j / 64) ** 2)
                hue = hue + 0.02 * np.sin(2 * np.pi * j / 128)
            rgb[self.first[k]:self.first[k + 1]] = [hsv(h, TIER_SAT[k], v) for h, v in zip(hue, val)]
        lvl = self.heavy_lvl
        rgb[lvl == 1] = mix(rgb[lvl == 1], HOT, 0.45)
        rgb[lvl == 2] = HOT
        self.bar_rgb = rgb
        self.bar_duty = np.choose(lvl, [DUTY, 0.54, 0.64])
        gain = np.choose(lvl, [1.0, 1.25, 1.6])
        eff = np.concatenate([rgb * gain[:, None], np.ones((self.total, 1))], 1)     # RVB + couverture
        self.bar_eff = eff
        self.bar_cum = np.concatenate([np.zeros((1, 4)), np.cumsum(eff * self.bar_duty[:, None], 0)])

    def integ(self, x):
        """intégrale du motif (couleur, couverture) de la profondeur 0 à x"""
        x = np.clip(x, 0, self.total)
        i = np.minimum(np.floor(x).astype(int), self.total - 1)
        return self.bar_cum[i] + self.bar_eff[i] * np.minimum(x - i, self.bar_duty[i])[:, None]

    # --- état à l'instant tau
    def state(self, tau):
        """(palier affiché, en traversée ?, front de casse, hauteur de la balle, avancement u)"""
        k = int(np.searchsorted(self.land, tau, "right")) - 1
        if tau < self.bounce[k]:
            u = (tau - self.land[k]) / self.T[k]
            return k, True, self.first[k] + TIERS[k] * float(self.profile(k, u)), 0.0, float(u)
        nxt = self.land[k + 1] if k < NT - 1 else self.D
        s0, s1 = self.S(self.bounce[k]), self.S(nxt)
        u = float((self.S(tau) - s0) / (s1 - s0))
        depth = float(self.first[k + 1]) if (k < NT - 1 or tau < self.refill) else 0.0
        return k, False, depth, BOUNCE_H[k] * 4 * u * (1 - u), u

    def broken(self, tau):
        return 0 if tau >= self.refill else int(np.searchsorted(self.break_t, tau, "right"))

    def frame_of(self, tau):
        return np.floor(np.mod(np.asarray(tau) - self.cut, self.D) * FPS + 1e-6).astype(int) % self.nf

    def since(self, tau, event):
        """temps écoulé depuis la dernière occurrence de event"""
        return np.mod(tau - event, self.D)

    # --- caméra : suit le front de casse et recule à chaque palier
    def _camera(self):
        nf = self.nf
        self.tau = np.mod(np.arange(nf) / FPS + self.cut, self.D)
        z = np.zeros(nf)
        self.cam, self.cam_prev, self.sp, self.surf, self.scroll = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
        self.k_f, self.plow_f = np.zeros(nf, int), np.zeros(nf, bool)
        self.u_f, self.h_f, self.depth_f = z.copy(), z.copy(), z.copy()
        cam, sp, scroll, prev = 0.0, float(SPACING[0]), 0.0, None
        for f2 in range(2 * nf):                 # un premier tour pour partir d'un état stable
            f = f2 % nf
            tau = float(self.tau[f])
            k, plow, depth, h, u = self.state(tau)
            kz = k if (plow or (k == NT - 1 and tau < self.refill)) else (k + 1) % NT
            if f == 0:
                scroll = 0.0
            if prev is not None and (prev < self.refill <= tau):
                cam, sp = 0.0, float(SPACING[0])          # le cadre se remplit d'un coup
            pc = cam
            dts = float(self.tscale(tau)) / FPS
            sp += (SPACING[kz] - sp) * (1 - math.exp(-dts * 2.2))
            cam += (depth - cam) * (1 - math.exp(-dts * 7))
            cam = max(cam, depth - LAG_PX / sp)
            scroll += min(max(cam - pc, 0.0) * sp, 70.0)
            prev = tau
            if f2 >= nf:
                self.cam[f], self.cam_prev[f], self.sp[f], self.scroll[f] = cam, pc, sp, scroll
                self.surf[f] = SURF_Y + (depth - cam) * sp
                self.k_f[f], self.plow_f[f], self.u_f[f], self.h_f[f], self.depth_f[f] = k, plow, u, h, depth
        self.scroll_total = float(self.scroll[-1])
        self.ball_x = self.x(self.tau)
        self.ball_y = self.surf - BALL_R - self.h_f + np.where(self.plow_f, 6.0, 0.0)

    def dscroll(self, f, f0):
        """défilement (px, plafonné à chaque image) entre l'image f0 et l'image f, en tenant compte de la boucle"""
        d = self.scroll[f] - self.scroll[f0]
        return np.where(np.asarray(f0) > f, d + self.scroll_total, d)

    # --- ondes de choc et « x2 »
    def _events(self):
        self.rings, self.popups, self.kicks = [], [], []      # kicks : (tau, tremblement, éclair)
        for k in range(NT):
            t, col = self.land[k], TIER_RGB[k]
            if k == NT - 1:
                for sp, c in ((1700, HOT), (1000, GOLD)):
                    self.rings.append((t, float(self.x(t)), c, sp, 0.7, 10))
                self.kicks.append((t, 34.0, 0.50))
            else:
                self.rings.append((t, float(self.x(t)), col, 1000 + 70 * k, 0.50, 7 + k))
                self.kicks.append((t, 8 + 2.2 * k, 0.0))
            t = self.bounce[k]
            if k == NT - 1:
                for sp in (1900, 1100):
                    self.rings.append((t, float(self.x(t)), GOLD, sp, 0.7, 10))
                self.kicks.append((t, 36.0, 0.55))
            else:
                self.rings.append((t, float(self.x(t)), TIER_RGB[k + 1], 850, 0.45, 6))
                self.kicks.append((t, 7 + 2.0 * k, 0.03 + 0.012 * k))
                self.popups.append((t, float(np.clip(self.x(t), 250, 810))))
        for t, i, k, lvl in self.heavy:
            self.kicks.append((t, (4 + 1.3 * k) if lvl == 2 else (2 + 0.8 * k), 0.0))
            if lvl == 2:
                self.rings.append((t, float(self.break_x[i]), HOT, 520, 0.28, 4))

    # --- débris : chacun est une fonction du temps (position de départ, vitesse, durée de vie)
    def _particles(self, rng):
        acc = []

        def emit(t, x, vx, vy, life, size, shard, rgb):
            t = np.mod(np.asarray(t, float), self.D)
            fi = self.frame_of(t)
            acc.append((t, np.asarray(x, float), self.surf[fi], vx, vy, life, size, shard, rgb, fi))

        def burst(t, x, n, col, vmin, vmax, up=0.0, life=(0.4, 0.9), size=(3, 7), cone=None, shard_p=0.3, white=0.3):
            a = rng.uniform(0, 2 * np.pi, n) if cone is None else -np.pi / 2 + rng.uniform(-cone, cone, n)
            v = rng.uniform(vmin, vmax, n)
            rgb = np.tile(np.asarray(col, float), (n, 1)) if col is not None else np.array([hsv(h) for h in rng.random(n)])
            rgb = rgb + (255 - rgb) * (rng.random(n) * white)[:, None]
            emit(np.full(n, t), x + rng.uniform(-10, 10, n), np.cos(a) * v, np.sin(a) * v - up,
                 rng.uniform(*life, n), rng.uniform(*size, n), rng.random(n) < shard_p, rgb)

        # chaque barrière cassée
        n = np.floor(np.array(PART_PER_BAR)[self.k_of] + rng.random(self.total)).astype(int)
        n += (14 + 3 * self.k_of) * (self.heavy_lvl == 2) + (6 + self.k_of) * (self.heavy_lvl == 1)
        idx = np.repeat(np.arange(self.total), n)
        m, kk = len(idx), self.k_of[idx]
        side = rng.choice([-1.0, 1.0], m)
        fountain = rng.random(m) < 0.7
        ang = rng.uniform(-1.15, 1.15, m)
        spd = rng.uniform(300, 950, m) * (1 + 0.10 * kk)
        shard = rng.random(m) < np.array(SHARD_P)[kk]
        rgb = self.bar_rgb[idx]
        rgb = rgb + (255 - rgb) * (np.where(shard, 0.1, 0.5) * rng.random(m))[:, None]
        emit(self.break_t[idx] + rng.uniform(0, 0.012, m), self.break_x[idx] + side * rng.uniform(6, 44, m),
             np.where(fountain, np.sin(ang) * spd, side * rng.uniform(280, 900, m)),
             np.where(fountain, -np.cos(ang) * spd, -rng.uniform(40, 380, m)),
             rng.uniform(0.35, 0.85, m) + 0.03 * kk,
             np.where(shard, rng.uniform(5, 11, m) * (1.5 - 0.07 * kk), rng.uniform(2.2, 4.5, m)), shard, rgb)
        # atterrissages, rebonds, impact final
        for k in range(NT):
            t, x, col = self.land[k], float(self.x(self.land[k])), TIER_RGB[k]
            if k == NT - 1:
                burst(t, x, 420, GOLD, 300, 2300, 200, (0.6, 1.5), (4, 10), 1.5, 0.3, 0.6)
                burst(t, x, 160, HOT, 200, 1200, 100, (0.4, 1.0), (3, 6), None, 0.0, 0.8)
            else:
                burst(t, x, 44 + 16 * k, col, 350, 1100 + 130 * k, 140, (0.45, 1.05), (4, 10), 1.5, 0.4)
            t, x = self.bounce[k], float(self.x(self.bounce[k]))
            if k == NT - 1:
                burst(t, x, 420, None, 300, 1700, 450, (0.9, 1.9), (4, 10), None, 0.5, 0.15)
                xs = np.repeat(np.arange(BOX_L + 14, BOX_R - 14, 14.0), 2)
                emit(np.full(len(xs), t), xs, rng.uniform(-260, 260, len(xs)), -rng.uniform(160, 760, len(xs)),
                     rng.uniform(0.7, 1.5, len(xs)), rng.uniform(4, 9, len(xs)), rng.random(len(xs)) < 0.3,
                     np.tile(np.asarray(GOLD, float), (len(xs), 1)))
            else:
                burst(t, x, 14 + 6 * k, TIER_RGB[k + 1], 200, 500 + 90 * k, 100, cone=1.35)
        c = [np.concatenate([a[j] for a in acc]) for j in range(10)]
        self.p_t, self.p_x, self.p_y, self.p_vx, self.p_vy, self.p_life, self.p_size, self.p_shard, self.p_rgb, self.p_f0 = c
        self.p_S0 = self.S(self.p_t)
        self.p_rot, self.p_rotv = rng.uniform(0, np.pi, len(self.p_t)), rng.uniform(-14, 14, len(self.p_t))

    # --- tremblement, éclair et énergie, image par image
    def _per_frame(self, rng):
        nf = self.nf
        k, u = self.k_f, self.u_f
        shake = np.where(self.plow_f, (1.5 + 0.9 * k) * (0.45 + 0.55 * u), 0.0)
        flash = np.zeros(nf)
        for t, s, fl in self.kicks:
            d = self.since(self.tau, t)
            shake = np.maximum(shake, s * np.exp(-9 * d))
            flash = np.maximum(flash, fl * np.exp(-6 * d))
        self.shake, self.flash = shake, flash
        self.noise = rng.uniform(-1, 1, (nf, 2))
        self.slow = np.clip(1 - self.tscale(self.tau), 0, 1)
        self.energy = np.clip(0.11 * (k + 1) * np.where(self.plow_f, 0.6 + 0.4 * u, 0.5) + 1.2 * flash, 0, 1.5)
        self.video_time = lambda tau: float(np.mod(tau - self.cut, self.D))

    def describe(self):
        out = [f"durée {self.D:.3f} s, {self.nf} images, {self.total} barrières, un temps = {self.beat:.3f} s"]
        for k in range(NT):
            out.append(f"  palier {TIERS[k]:>4} : impact à {self.video_time(self.land[k]):6.2f} s, "
                       f"rebond à {self.video_time(self.bounce[k]):6.2f} s")
        out.append(f"  le cadre se remplit à {self.video_time(self.refill):.2f} s, la balle repart à "
                   f"{self.video_time(0.0):.2f} s")
        return "\n".join(out)


# ---------------------------------------------------------------- audio
PROGS = [  # suites d'accords (demi-tons depuis le la)
    [(0, 3, 7, 10), (-4, 0, 3, 7), (3, 7, 10, 14), (-2, 2, 5, 10)],
    [(0, 3, 7, 12), (5, 8, 12, 15), (-4, 0, 3, 8), (-2, 2, 5, 8)],
    [(3, 7, 10, 14), (-2, 2, 5, 9), (0, 3, 7, 10), (-4, 0, 3, 7)],
]
DOM = (-5, -1, 2, 5)             # dominante : appelle le retour au premier accord, donc la boucle
SUS = (-5, 0, 2, 7)              # accord suspendu, juste avant le silence
TG = [0.66, 0.71, 0.76, 0.81, 0.86, 0.91, 0.96, 1.00]      # timbre et dosage des couches à chaque palier
STEP_DB = 0.75                   # hausse du niveau d'un palier au suivant, mesurée sur le mixage et imposée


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


def build_audio(tl, seed):
    """renvoie (son stéréo de la durée exacte de la vidéo, mesures de contrôle) ; le son boucle sans raccord"""
    n = tl.nf * SR // FPS
    L, R, low = np.zeros(n), np.zeros(n), np.zeros(n)
    prog = PROGS[seed % len(PROGS)]
    key = 220.0 * 2 ** ((seed * 5 % 7 - 3) / 12 if seed else 0)
    b, g16 = tl.beat, tl.beat / 4
    cache = {}

    def note(semi, k):
        if (semi, k) not in cache:
            cache[semi, k] = pluck(key * 2 ** (semi / 12), dec=5 + max(0, semi) * 0.12, bright=0.8 + 0.12 * k)
        return cache[semi, k]

    def pan(sig, t, g=1.0, x=CX):
        p = float(np.clip((x - CX) / (BW / 2), -1, 1)) * 0.55
        add(L, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        add(R, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    def chord_at(k, c):
        last = k == NT - 1 and c >= (PLOW_BEATS[k] - 4) // 4         # fin du dernier palier : dominante
        return DOM if last else prog[(k + c) % 4]

    ticks = []
    for j in range(8):
        nz = noise(0.028, 170, 2500 + 500 * j, 11000, 40 + j)
        tt = np.arange(len(nz)) / SR
        ticks.append(nz * 0.8 + np.sin(2 * np.pi * (2600 + 420 * j) * tt) * np.exp(-tt * 260) * 0.5)
    thud = sweep(145, 55, 0.25, 14, 30)
    crunch = noise(0.16, 30, 600, 6000, 7)
    knock = noise(0.06, 70, 300, 2500, 9)
    hiss = [band(np.random.default_rng(s).standard_normal(n), 3000, 16000) for s in (21, 22)]
    # grésillement continu : suit le nombre de barrières cassées par seconde
    bins = int(round(tl.D * 100))
    hist = np.bincount((tl.break_t * 100).astype(int), minlength=bins)[:bins] * 100.0
    win = np.hanning(9)
    rate = np.convolve(np.concatenate([hist[-4:], hist, hist[:4]]), win / win.sum(), "valid")
    crackle = np.interp(np.arange(n) / SR, (np.arange(bins) + 0.5) / 100, np.sqrt(rate / 900.0), period=tl.D) * 0.05
    L += hiss[0] * crackle
    R += hiss[1] * crackle

    for k in range(NT):
        p0, T, nb, gk = tl.land[k], tl.T[k], PLOW_BEATS[k], TG[k]
        # arpège sur la grille des doubles croches, calé sur la barrière la plus proche
        for j in range(nb * 4):
            tg = p0 + j * g16
            i = int(np.clip(np.searchsorted(tl.break_t, tg), tl.first[k], tl.first[k + 1] - 1))
            if i > tl.first[k] and abs(tl.break_t[i - 1] - tg) < abs(tl.break_t[i] - tg):
                i -= 1
            tb = float(tl.break_t[i]) if abs(tl.break_t[i] - tg) < g16 * 0.45 else tg
            u = j / (nb * 4)
            ch = chord_at(k, j // 16)
            wp = j % 14
            step = (wp if wp <= 7 else 14 - wp) + int(u * 5)
            semi = ch[step % 4] + 12 * (step // 4)
            a = (0.17 + 0.07 * u) * gk * (1.35 if j % 4 == 0 else 1.0)
            x = float(tl.x(tb))
            pan(note(semi, k), tb, a, x)
            if k >= 3 and j % 4 == 0:
                pan(note(semi + 12, k), tb, a * 0.45, x)             # octave sur les temps
            if k >= 4 and j % 2 == 1:
                pan(note(semi + 12, k), tb, a * 0.40, x)             # deuxième voix
            if k >= 6:
                pan(note(semi + 19, k), tb + g16 / 2, a * 0.30, x)   # triples croches
        # un tic par barrière cassée
        last = -1.0
        for i in range(tl.first[k], tl.first[k + 1]):
            tb = tl.break_t[i]
            if tb - last < 1 / 70:
                continue
            last = tb
            u = (tb - p0) / T
            pan(ticks[i % 8], tb, (0.07 + 0.05 * u) * gk, tl.break_x[i])
        # nappe d'accords et montée pendant la traversée
        m = int(SR * T)
        t = np.arange(m) / SR
        env = np.minimum(1, t / 0.25) * np.minimum(1, (T - t) / 0.06)
        if k >= 1:
            nap, seg = np.zeros(m), 4 * b
            for c in range(int(math.ceil(T / seg - 1e-6))):
                a0, a1 = int(c * seg * SR), min(m, int((c + 1) * seg * SR))
                tt = t[a0:a1]
                s = sum(np.sin(2 * np.pi * key / 2 * 2 ** (sm / 12) * tt) + 0.5 * np.sin(2 * np.pi * key * 2 ** (sm / 12) * tt)
                        for sm in chord_at(k, c))
                q = np.arange(a1 - a0)
                nap[a0:a1] += s * np.minimum(1, q / (0.04 * SR)) * np.minimum(1, (a1 - a0 - q) / (0.04 * SR))
            add(low, nap * env, p0, 0.016 + 0.005 * k)
        rise = np.sin(2 * np.pi * np.cumsum(90 + 520 * (t / T) ** 2) / SR) * (t / T) ** 2 * env
        add(low, rise, p0, 0.05 * min(1, (k + 1) / 6))
        if k >= 4:
            for buf, hs in ((L, hiss[0]), (R, hiss[1])):
                add(buf, hs[:m] * (t / T) ** 2.5 * env, p0, 0.02 + 0.01 * (k - 4))
        # barrières lourdes : un coup sourd et une note claire sur chaque temps
        for th, i, kk, lvl in tl.heavy:
            if kk == k:
                add(low, thud, th, (0.20 + 0.022 * k) * (1.0 if lvl == 2 else 0.6))
                pan(knock, th, 0.16 * gk * (1.0 if lvl == 2 else 0.6), tl.break_x[i])
                if lvl == 2:
                    root = chord_at(k, int((th - p0) / (4 * b)))[0]
                    pan(pluck(key * 2 ** ((root + 24) / 12), dur=0.5, dec=9, bright=1.4), th, 0.13 * gk, tl.break_x[i])
        # atterrissage
        x0 = float(tl.x(p0))
        if k == NT - 1:                                             # la plus grosse casse, après le silence
            add(low, sweep(150, 38, 1.8, 2.2, 14, 2.5), p0, 0.66)
            add(low, sweep(300, 76, 0.9, 5.0, 18, 1.5), p0, 0.28)
            crash = noise(1.6, 2.6, 1500, 15000, 11)
            add(L, crash, p0, 0.34)
            add(R, noise(1.6, 2.6, 1500, 15000, 12), p0, 0.34)
            for j, sm in enumerate((-12, 0, 3, 7, 12, 15, 19, 24)):
                pan(pluck(key * 2 ** (sm / 12), dur=2.6, dec=1.7, bright=1.6), p0 + j * 0.004, 0.15)
        else:
            pan(crunch, p0, 0.19 + 0.03 * k, x0)
            add(low, thud, p0, 0.25 + 0.03 * k)
            pan(knock, p0, 0.2 + 0.02 * k, x0)
            root = chord_at(k, 0)[0]
            sig = pluck(key / 2 * 2 ** (root / 12), dur=1.2, dec=2.5)
            add(low, sig, p0, 0.16 + 0.02 * k)
        # rebond, de plus en plus lourd
        e, power = tl.bounce[k], (k + 1) / NT
        if k == NT - 1:                                             # impact final : dominante, puis le cadre se remplit
            add(low, sweep(165, 45, 1.5, 2.6, 16, 2.2), e, 0.60)
            add(L, noise(1.3, 3.0, 1800, 15000, 13), e, 0.30)
            add(R, noise(1.3, 3.0, 1800, 15000, 14), e, 0.30)
            for j, sm in enumerate((-17, -5, -1, 2, 5, 7, 11, 14)):
                pan(pluck(key * 2 ** (sm / 12), dur=2.0, dec=2.2, bright=1.5), e + j * 0.004, 0.14)
        else:
            ch = SUS if k == NT - 2 else prog[(k + 1) % 4]
            add(low, sweep(200 + 60 * power, 48, 0.5 + 0.7 * power, 9 - 5 * power), e, 0.30 + 0.32 * power)
            pan(noise(0.05, 90, 800, 9000, 3), e, 0.10 + 0.08 * power)
            for j, sm in enumerate(ch):
                pan(pluck(key * 2 ** (sm / 12), dur=1.4, dec=3), e + j * 0.012, 0.09 + 0.07 * power)
    # le cadre se remplit : glissando montant, puis levée vers le premier accord
    m = int(SR * 0.14)
    t = np.arange(m) / SR
    zip_ = np.sin(2 * np.pi * np.cumsum(300 + 1700 * (t / 0.14) ** 2) / SR) * np.sin(np.pi * t / 0.14) ** 0.5
    pan(zip_, tl.refill, 0.10)
    pan(noise(0.16, 20, 2000, 12000, 17, attack=0.05), tl.refill, 0.10)
    steps = int(round((tl.D - tl.refill) / g16))
    for j in range(1, steps):
        sm = DOM[j % 4] + 12 * (j // 4)
        pan(pluck(key * 2 ** (sm / 12), dur=0.5, dec=8), tl.refill + j * g16, 0.07 + 0.012 * j)
    for th in tl.wall_hits:
        pan(pluck(key * 2, dur=0.15, dec=30), th, 0.04, float(tl.x(th)))
    low = np.tanh(low)                            # les plus gros coups graves sont arrondis, jamais écrêtés
    # réverbération par convolution circulaire (les graves restent secs) : la queue du son revient au début
    ir_len = int(SR * 1.4)
    tt = np.arange(ir_len) / SR
    chans = []
    for buf, s in ((L, 7), (R, 8)):
        ir = np.zeros(n)
        ir[:ir_len] = np.random.default_rng(s).standard_normal(ir_len) * np.exp(-tt * 5) * 0.024
        ir[0] = 1.0
        chans.append(np.fft.irfft(np.fft.rfft(buf) * np.fft.rfft(ir), n) + low)
    st = np.stack(chans, 1)
    # silence juste avant le dernier palier
    a0, a1, a2 = (int(x * SR) for x in (tl.bounce[NT - 2] + 0.26, tl.bounce[NT - 2] + 0.35, tl.slam))
    duck = np.ones(n)
    duck[a0:a1] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, a1 - a0))
    duck[a1:a2] = 0.0
    duck[a2 - 48:a2] = np.linspace(0, 1, 48)
    st *= duck[:, None]
    # montée régulière : on mesure chaque palier dans la bande qu'un téléphone restitue (200 Hz à 8 kHz),
    # puis un gain lent le place STEP_DB au-dessus du précédent. Les transitions tombent sur les impacts.
    sp, fr = np.fft.rfft(st.mean(1)), np.fft.rfftfreq(n, 1 / SR)
    mid = np.fft.irfft(sp * ((fr >= 200) & (fr < 8000)), n)
    lev = [math.sqrt(float(np.mean(mid[int((tl.land[k] + 0.3) * SR):int(tl.bounce[k] * SR)] ** 2))) for k in range(NT)]
    corr = [float(np.clip(lev[0] * 10 ** (STEP_DB * k / 20) / lev[k], 0.7, 1.6)) for k in range(NT)]
    gain = np.repeat(corr, np.diff(np.concatenate([(tl.land * SR).astype(int), [n]])))
    ramp = np.hanning(int(0.06 * SR))
    gain = np.fft.irfft(np.fft.rfft(gain) * np.fft.rfft(np.roll(np.concatenate([ramp / ramp.sum(), np.zeros(n - len(ramp))]), -len(ramp) // 2)), n)
    st *= gain[:, None]
    peak0 = float(np.abs(st).max())
    thr = peak0 * 10 ** (-6 / 20)                 # au plus 6 dB de réduction, sur les plus gros coups seulement
    st, gmin, active = limiter(st, thr)
    st *= 0.89 / thr                              # crête à -1 dB : aucune saturation
    mid = np.fft.irfft(np.fft.rfft(st.mean(1)) * ((fr >= 200) & (fr < 8000)), n)
    tiers = [20 * math.log10(math.sqrt(float(np.mean(mid[int((tl.land[k] + 0.3) * SR):int(tl.bounce[k] * SR)] ** 2))))
             for k in range(NT)]
    sil = st[int((tl.bounce[NT - 2] + 0.36) * SR):int(tl.slam * SR) - 60]
    st = np.roll(st, -int(round(tl.cut * SR)), 0)  # l'échantillon 0 est la première image
    info = {"peak": float(np.abs(st).max()), "clipped": int((np.abs(st) >= 0.999).sum()),
            "limit_db": 20 * math.log10(gmin), "limit_active": active, "tiers": tiers,
            "silence_peak": float(np.abs(sil).max()), "first_second": 20 * math.log10(math.sqrt(float(np.mean(st[:SR] ** 2))))}
    return st, info


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.round(st * 32767).astype("<i2").tobytes())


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


def init(seed, duration, title):
    tl = Timeline(seed, duration)
    G.clear()
    G.update(tl=tl, face=load_face(), title=title.split("|"))
    # fond : dégradé presque noir, un peu plus sombre sur les bords
    ys, xs = np.mgrid[0:H, 0:W]
    q = (ys / H)[:, :, None]
    bg = np.array(BG_TOP)[None, None, :] * (1 - q) + np.array(BG_BOT)[None, None, :] * q
    r2 = ((xs - CX) / (W * 0.75)) ** 2 + ((ys - H / 2) / (H * 0.75)) ** 2
    bg = bg * (1 - 0.45 * np.clip(r2, 0, 1))[:, :, None]
    G["bg"] = np.concatenate([np.round(bg[:, :, ::-1]), np.full((H, W, 1), 255.0)], 2).astype(np.uint8)
    # halo d'ambiance autour du cadre, en quart de résolution
    qy, qx = np.mgrid[0:H // 4, 0:W // 4] * 4 + 2
    G["qy"], G["qx"] = qy, qx
    G["amb"] = np.exp(-(((qx - CX) / 520) ** 2 + ((qy - (BOX_T + BOX_B) / 2) / 760) ** 2))[:, :, None]
    # masque arrondi de l'intérieur du cadre
    ms = skia.Surface(BW, BH)
    ms.getCanvas().drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeWH(BW, BH), 9, 9), skia.Paint(AntiAlias=True, Color=0xFFFFFFFF))
    G["mask"] = (ms.toarray()[:, :, 3:4] / 255.0).astype(np.float32)
    G["scene"] = np.zeros((H, W, 4), np.uint8)
    G["out"] = np.zeros((H, W, 4), np.uint8)
    # l'ordre des octets (B, V, R, A) est imposé : l'ordre par défaut de skia dépend du système
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    # flou du halo : deux gaussiennes (serrée et large) appliquées dans le domaine de Fourier
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.55 * np.exp(-2 * np.pi ** 2 * 2.4 ** 2 * f2) + 0.38 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]
    rng = np.random.default_rng(5)
    G["dust"] = np.stack([rng.uniform(0, W, 46), rng.uniform(0, H, 46), rng.integers(1, 3, 46), rng.integers(1, 4, 46),
                          rng.uniform(1.5, 4, 46)], 1)


def bars_layer(tl, f, tau, bx, by, k):
    """intérieur du cadre : (BH, BW, 3) en RVB. Chaque ligne de l'écran vient d'une intégrale exacte du motif
    des barrières, ce qui donne à la fois l'anticrénelage et le flou de mouvement."""
    cam, camp, sp = tl.cam[f], tl.cam_prev[f], tl.sp[f]
    nb = tl.broken(tau)
    ys = np.arange(BOX_T, BOX_B)
    xs = np.arange(BW, dtype=np.float32)
    d0 = cam + (ys - SURF_Y) / sp
    smear = min(max(cam - camp, 0.0), 90.0 / sp) * 0.6
    a, b = d0 - smear, d0 + 1.0 / sp
    ic = (tl.integ(b) - tl.integ(a)) / (b - a)[:, None]
    col, cov = ic[:, :3], ic[:, 3]
    i = np.clip(np.floor(d0).astype(int), 0, tl.total - 1)
    is_b = (i < nb) & (d0 < nb) & (d0 >= 0)
    q = np.clip(np.where(is_b, (tau - tl.break_t[i]) / WAKE, 0.0), 0, 1)
    fade = np.where(is_b, (1 - q) ** 0.6, 1.0)
    # cœur clair des barrières (aspect tube néon), tant qu'elles sont assez grosses pour le voir
    core_w, core_o = 0.14, 0.15

    def cv(x):
        fl = np.floor(x)
        return fl * core_w + np.minimum(x - fl, core_w)
    core = (cv(b - core_o) - cv(a - core_o)) / (b - a) * np.clip((sp - 7) / 12, 0, 1) * ((d0 >= 0) & (d0 < tl.total))
    col = col + 255 * 0.38 * core[:, None]
    col = col + (255 * cov[:, None] - col) * (0.35 * np.where(is_b, (1 - q) ** 3, 0.0))[:, None]     # blanc au moment de la casse
    grow = None
    ra = tau - tl.refill
    if 0 <= ra < 0.7:                            # le cadre vient de se remplir : les barrières jaillissent du centre
        delay = 0.10 * np.clip(i / 14.0, 0, 1)
        gq = np.clip((ra - delay) / 0.09, 0, 1)
        grow = (1 - (1 - gq) ** 3) * (BW / 2)
        col = col + (255 * cov[:, None] - col) * (0.85 * np.exp(-np.maximum(ra - delay, 0) / 0.12))[:, None]
    col = col * fade[:, None]
    img = np.repeat(col[:, None, :].astype(np.float32), BW, 1)
    # sillage en V : les barrières cassées s'ouvrent depuis la balle, bord blanc
    rows = np.nonzero(is_b & (q < 1))[0]
    if len(rows):
        gap = 30 + q[rows] ** 1.3 * 800
        dist = np.abs(xs[None, :] - (tl.break_x[i[rows]] - BOX_L)[:, None])
        tip = (dist >= gap[:, None]) & (dist < (gap + 10 + 8 * (1 - q[rows]))[:, None])
        sub = img[rows]
        sub[dist < gap[:, None]] = 0
        tipc = (255 * cov[rows] * (1 - q[rows]) ** 0.8)[:, None, None]
        sub = np.where(tip[:, :, None], np.maximum(sub, tipc), sub)
        img[rows] = sub
    if grow is not None:
        img *= (np.abs(xs[None, :] - BW / 2) <= grow[:, None])[:, :, None]
    img[:, :INSET] = 0
    img[:, BW - INSET:] = 0
    # sol doré, tout au fond
    fy = SURF_Y + (tl.total - cam) * sp - BOX_T
    if tau < tl.refill and fy < BH:
        y0, y1 = int(max(fy, 0)), int(min(fy + 26, BH))
        if y1 > y0:
            img[y0:y1] = GOLD
    # la balle éclaire les barrières autour d'elle
    sig = 210.0
    gy = np.exp(-((ys - by) / sig) ** 2 / 2).astype(np.float32)
    gx = np.exp(-((xs + BOX_L - bx) / (sig * 1.25)) ** 2 / 2).astype(np.float32)
    fall = 1 - 0.38 * np.clip((ys - SURF_Y - 260) / 380, 0, 1)
    img *= ((0.42 + 0.04 * k + 0.72 * gy[:, None] * gx[None, :]) * fall[:, None].astype(np.float32))[:, :, None]
    tint = np.asarray(FILL, np.float32) + TIER_RGB[k].astype(np.float32) * (0.015 + 0.02 * float(tl.energy[f]))
    return np.maximum(img, tint) * G["mask"] + G["bg"][BOX_T:BOX_B, BOX_L:BOX_R, 2::-1] * (1 - G["mask"])


def draw_particles(c, tl, f, tau):
    age = np.mod(float(tl.S(tau)) - tl.p_S0, tl.S_total)
    idx = np.nonzero(age < tl.p_life)[0]
    if not len(idx):
        return
    a = age[idx]
    q = 1 - a / tl.p_life[idx]
    x = tl.p_x[idx] + tl.p_vx[idx] * a
    y = tl.p_y[idx] + tl.p_vy[idx] * a + 0.5 * GRAV * a * a - 0.25 * tl.dscroll(f, tl.p_f0[idx])
    vx, vy = tl.p_vx[idx], tl.p_vy[idx] + GRAV * a
    on = (x > -60) & (x < W + 60) & (y > -60) & (y < H + 60)
    sh = tl.p_shard[idx]
    size = tl.p_size[idx]
    # éclats : petits rectangles qui tournent
    ang = tl.p_rot[idx] + tl.p_rotv[idx] * a
    hx, hy = np.cos(ang) * size * 1.15, np.sin(ang) * size * 1.15
    rgb = tl.p_rgb[idx] * np.clip(q * 1.8, 0, 1)[:, None] * 0.95
    p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, BlendMode=skia.BlendMode.kPlus)
    for j in np.nonzero(sh & on)[0].tolist():
        p.setColor(C(rgb[j]))
        p.setStrokeWidth(float(size[j]) * 0.9)
        c.drawLine(float(x[j] - hx[j]), float(y[j] - hy[j]), float(x[j] + hx[j]), float(y[j] + hy[j]), p)
    # étincelles : traits dans le sens du mouvement, blancs au départ
    spd = np.hypot(vx, vy) + 1e-6
    ln = np.clip(spd * 0.022, 4, 46)
    tx, ty = vx / spd * ln, vy / spd * ln
    rgb = (tl.p_rgb[idx] + (255 - tl.p_rgb[idx]) * np.clip(q * 1.5 - 0.6, 0, 1)[:, None]) * np.clip(q * 1.6, 0, 1)[:, None]
    p.setStrokeCap(skia.Paint.kRound_Cap)
    for j in np.nonzero(~sh & on)[0].tolist():
        p.setColor(C(rgb[j]))
        p.setStrokeWidth(float(size[j]) * 0.55 + 1)
        c.drawLine(float(x[j]), float(y[j]), float(x[j] - tx[j]), float(y[j] - ty[j]), p)


def frame(f):
    """dessine l'image f (0 = première image) et renvoie le tableau BGRA (H, W, 4)"""
    tl = G["tl"]
    f = int(f) % tl.nf
    tau = float(tl.tau[f])
    k, plow, u, h = int(tl.k_f[f]), bool(tl.plow_f[f]), float(tl.u_f[f]), float(tl.h_f[f])
    bx, by, surf = float(tl.ball_x[f]), float(tl.ball_y[f]), float(tl.surf[f])
    slow, energy = float(tl.slow[f]), float(tl.energy[f])
    S_now = float(tl.S(tau))
    kn = (k + 1) % NT
    ball_col = TIER_RGB[k] if plow else mix(TIER_RGB[k], TIER_RGB[kn], smooth(u, 0.15, 0.9))   # la balle se charge en l'air
    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    # poussières lumineuses en fond : elles filent vers le haut quand la balle descend
    t = f / FPS
    for x, y, m1, m2, r in G["dust"]:
        yy = (y - m1 * H / tl.D * t - m2 * H * tl.scroll[f] / tl.scroll_total) % H
        c.drawCircle(float(x), float(yy), float(r), skia.Paint(AntiAlias=True, Color=skia.Color(150, 140, 255, 70)))
    scene[BOX_T:BOX_B, BOX_L:BOX_R, :3] = np.clip(bars_layer(tl, f, tau, bx, by, k), 0, 255)[:, :, ::-1]
    # cadre
    fc = mix(FRAME_COL, TIER_RGB[k], min(0.6, 0.2 + 0.3 * energy))
    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(BOX_L - 3, BOX_T - 3, BOX_R + 3, BOX_B + 3), 12, 12),
                skia.Paint(AntiAlias=True, Color=C(fc), Style=skia.Paint.kStroke_Style, StrokeWidth=6 + 0.4 * k))
    # ondes de choc
    for te, x, col, speed, life, wd in tl.rings:
        a = (S_now - float(tl.S(te))) % tl.S_total
        if a < life:
            q = 1 - a / life
            y = float(tl.surf[tl.frame_of(te)] - 0.25 * tl.dscroll(f, tl.frame_of(te)))
            r = 24 + speed * a
            c.drawOval(skia.Rect.MakeLTRB(x - r, y - r * 0.42, x + r, y + r * 0.42),
                       skia.Paint(AntiAlias=True, Color=C(np.asarray(col) * q ** 1.5), BlendMode=skia.BlendMode.kPlus,
                                  Style=skia.Paint.kStroke_Style, StrokeWidth=wd * q + 1))
    draw_particles(c, tl, f, tau)
    if slow > 0.01:                              # ralenti : tout s'assombrit sauf la balle
        lut = (np.arange(256) * (1 - 0.38 * slow)).astype(np.uint8)
        scene[:, :, :3] = lut[scene[:, :, :3]]
    # traînée, halo, balle
    pts = [(bx, by)]
    for j in range(1, 15):
        fj = (f - j) % tl.nf
        pts.append((float(tl.ball_x[fj]), float(tl.ball_y[fj] - min(0.6 * tl.dscroll(f, fj), 30.0 * j))))
    P = np.array(pts)
    if math.hypot(*(P[0] - P[-1])) > 2:
        d = np.gradient(P, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-3)[:, None]
        hw = (BALL_R * 0.9 * (1 - np.arange(15) / 15))[:, None]
        path = skia.Path()
        path.moveTo(*(float(v) for v in (P + nrm * hw)[0]))
        for q in list(P + nrm * hw)[1:] + list(P - nrm * hw)[::-1]:
            path.lineTo(float(q[0]), float(q[1]))
        path.close()
        tp = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
        tp.setShader(skia.GradientShader.MakeLinear([pts[0], pts[-1]], [C(ball_col, 150), C(ball_col, 0)]))
        c.save()
        c.clipRect(skia.Rect.MakeLTRB(BOX_L, BOX_T, BOX_R, BOX_B))
        c.drawPath(path, tp)
        c.restore()
    if plow:                                     # éclat au point de casse : une pulsation par barrière, continu ensuite
        nb = tl.broken(tau)
        if nb > 0:
            e = math.exp(-(tau - float(tl.break_t[nb - 1])) / 0.05)
            sr = 75 + 9 * k
            sp_ = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
            sp_.setShader(skia.GradientShader.MakeRadial((bx, surf), sr, [C(mix(ball_col, (255, 255, 255), 0.7), (235 - 18 * k) * e), C(ball_col, 0)]))
            c.drawCircle(bx, surf, sr, sp_)
    rh = 125 + 14 * k + 60 * slow
    hp = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
    hp.setShader(skia.GradientShader.MakeRadial((bx, by), rh, [C(ball_col, 120 + 10 * k), C(ball_col, 0)]))
    c.drawCircle(bx, by, rh, hp)
    vy = (tl.ball_y[f] - tl.ball_y[(f - 1) % tl.nf]) * FPS
    sy = 1 + min(0.22, abs(vy) / 6500)
    if plow and float(tl.since(tau, tl.land[k])) < 0.07:
        sy = 0.86                                # écrasement à l'impact
    c.save()
    c.translate(bx, by)
    c.scale(1 / sy, sy)
    c.drawCircle(0, 0, BALL_R, skia.Paint(AntiAlias=True, Color=C(ball_col)))
    c.drawCircle(0, 0, BALL_R - 6, skia.Paint(AntiAlias=True, Color=0xFFFFFFFF))
    c.restore()
    # halo lumineux : image réduite, seuillée, floutée, puis ajoutée (avec l'ambiance et l'éclair)
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 34, 0) * 1.15
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    glow += G["amb"] * ball_col[None, None, ::-1] * (0.035 + 0.05 * energy)
    fl = float(tl.flash[f])
    if fl > 0.004:
        qy, qx = G["qy"], G["qx"]
        glow += (255 * fl * (0.10 + 1.6 * np.exp(-(((qx - bx) / 330) ** 2 + ((qy - surf) / 330) ** 2))))[:, :, None] \
            * (mix(ball_col, (255, 255, 255), 0.6)[::-1] / 255)[None, None, :]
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
    ox, oy = (int(round(v * tl.shake[f])) for v in tl.noise[f])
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
    c.save()                                     # la balle, redessinée par-dessus le halo : elle reste lisible
    c.translate(bx + ox, by + oy)
    c.scale(1 / sy, sy)
    c.drawCircle(0, 0, BALL_R + 1.5, skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 110), Style=skia.Paint.kStroke_Style, StrokeWidth=3))
    c.drawCircle(0, 0, BALL_R, skia.Paint(AntiAlias=True, Color=C(ball_col)))
    c.drawCircle(0, 0, BALL_R - 6, skia.Paint(AntiAlias=True, Color=0xFFFFFFFF))
    c.restore()
    # --- textes, tous hors des zones couvertes par TikTok
    lines = G["title"]
    y = 186.0
    for j, ln in enumerate(lines):
        big = len(lines) > 1 and j == len(lines) - 1
        size = 108 if big else 66
        size = min(size, size * 780 / max(1.0, font(size).measureText(ln)))
        if big:
            y += 30
        beat = 0.07 * math.exp(-8 * min(float(tl.since(tau, e)) for e in tl.bounce[:NT - 1])) if big else 0.0
        text(c, ln, CX, y, size, GOLD if big else (255, 255, 255), 8 if big else 7, 1 + beat)
        y += size * 0.73 + 8
    since = float(tl.since(tau, tl.land[k]))
    pop = math.exp(-7 * since) * (0.22 if k == NT - 1 else 0.3)
    if plow:
        hits = [float(tl.since(tau, th)) for th, _, kk, lvl in tl.heavy if kk == k and lvl == 2 and th <= tau]
        if hits:
            pop = max(pop, (0.02 + 0.006 * k) * math.exp(-10 * min(hits)))
    ncol = GOLD if k == NT - 1 else TIER_RGB[k] * 0.5 + 127
    text(c, str(TIERS[k]), CX, 462, NUM_SIZE[k], mix(ncol, (255, 255, 255), min(1, pop * 2.5)), 9, 1 + pop)
    for te, x in tl.popups:
        a = (S_now - float(tl.S(te))) % tl.S_total
        if a < 0.55:
            y = float(tl.surf[tl.frame_of(te)]) - 120 - 170 * a
            text(c, "x2", x, y, 104, (255, 255, 255), 7, min(1, a / 0.08) * min(1, (0.55 - a) / 0.12) + 0.001)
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
    ap.add_argument("--seed", type=int, default=0, help="change la trajectoire, les débris et la tonalité")
    ap.add_argument("--title", default="Every bounce breaks|2X more", help="lignes séparées par |")
    ap.add_argument("--duration", type=float, default=33.6, help="durée en secondes (32 à 35)")
    ap.add_argument("--out", default="double_drop_v2.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None,
                    help="exporte des images PNG sans ffmpeg : secondes séparées par des virgules, "
                         "ou slam (impact du dernier palier), last (dernière image)")
    ap.add_argument("--frames-dir", default="frames_v2", help="dossier des images de --frames")
    ap.add_argument("--wav", default=None, help="exporte le son seul en WAV, sans ffmpeg")
    a = ap.parse_args()
    if not 32 <= a.duration <= 35:
        ap.error("--duration doit être entre 32 et 35 s (au-delà, plus d'une seconde sans impact)")
    init(a.seed, a.duration, a.title)
    tl = G["tl"]
    print(tl.describe(), flush=True)
    if a.wav:
        os.makedirs(os.path.dirname(os.path.abspath(a.wav)), exist_ok=True)
        st, info = build_audio(tl, a.seed)
        write_wav(a.wav, st)
        print(f"Son écrit : {a.wav} ({len(st) / SR:.3f} s)")
        print(f"  crête {20 * math.log10(info['peak']):.2f} dB, {info['clipped']} échantillon saturé, limiteur "
              f"{info['limit_db']:.1f} dB au plus, actif {100 * info['limit_active']:.2f} % du temps")
        print("  niveau par palier, 200 Hz à 8 kHz (dB) : " + "  ".join(f"{TIERS[k]}: {v:.1f}" for k, v in enumerate(info["tiers"])))
        print(f"  première seconde {info['first_second']:.1f} dB, silence avant {TIERS[-1]} : crête {info['silence_peak']:.5f}")
    if a.frames:
        os.makedirs(a.frames_dir, exist_ok=True)
        for tok in a.frames.split(","):
            tok = tok.strip()
            f = tl.nf - 1 if tok == "last" else int(round((tl.video_time(tl.slam) + 0.05) * FPS)) if tok == "slam" \
                else int(round(float(tok) * FPS))
            path = os.path.join(a.frames_dir, f"v2_{f % tl.nf:05d}_{(f % tl.nf) / FPS:06.3f}s.png")
            save_png(frame(f), path)
            print("Image écrite :", path, flush=True)
    if a.wav or a.frames:
        return
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg est introuvable : le mp4 ne peut pas être écrit ici. "
                 "Sans ffmpeg, utiliser --frames (images PNG) et --wav (son).")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        st, info = build_audio(tl, a.seed)
        write_wav(wav, st)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast" if a.preview else "medium",
             "-crf", "24" if a.preview else "18", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out],
            stdin=subprocess.PIPE)
        jobs = a.jobs or max(1, min(8, (os.cpu_count() or 2) - 1))
        if jobs > 1:
            with Pool(jobs, initializer=init, initargs=(a.seed, a.duration, a.title)) as pool:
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
