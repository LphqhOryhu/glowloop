#!/usr/bin/env python3
"""
Wave Survival v2, épisode 1 : « How many waves can it survive? »
Vidéo TikTok verticale (1080x1920, 60 images/s), sans boucle : elle finit sur le classement.

La partie officielle (leaderboard.json) est rejouée avec wave_sim.py, qui décide de tout.
Ce script ne fait que l'image et le son. Il vérifie d'abord qu'il retrouve le résultat
officiel, puis garde l'état de chaque image : on peut donc exporter n'importe quelle
image sans dessiner les précédentes.

Dépendances : pip install -r requirements.txt   (skia-python, numpy)
              ffmpeg dans le PATH, seulement pour écrire le mp4
Police      : ../fonts/inter/Inter-ExtraBold.otf (fournie dans le dépôt)

Exemples :
    python wave_survival_v2.py                                      # vidéo finale : wave_survival_ep1.mp4
    python wave_survival_v2.py --frames 0,1,12,boss,40,ko,board,last  # images PNG, sans ffmpeg
    python wave_survival_v2.py --wav son.wav                        # son seul en WAV, sans ffmpeg
    python wave_survival_v2.py --preview --out essai.mp4            # encodage rapide
"""
import argparse
import json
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wave_sim as ws  # noqa: E402  (les règles : jamais modifiées ici)

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
EPISODE = 1                      # l'entrée de leaderboard.json à rejouer
# zones couvertes par l'interface de TikTok : rien d'important dedans
SAFE_TOP, SAFE_BOTTOM, SAFE_RIGHT = 150, 400, 140
AX, AY = 50, 600                 # coin haut gauche de l'arène à l'écran
SC = 880 / ws.AW                 # l'arène tient entre x = 50 et 930, y = 600 et 1517
AWP, AHP = int(round(ws.AW * SC)), int(round(ws.AH * SC))
CX = AX + AWP / 2
T_BOARD, T_SLAM, T_NEXT = 0.95, 1.75, 2.2    # après la défaite : classement, 1re place, « Who's next? » (4 s à l'écran)
BOARD_Y, ROW_Y, ROW_DY = 205, 330, 124       # fin : titre du classement, première ligne, écart des lignes
NEXT_Y, GRID_Y, GRID_DY = 968, 1085, 143     # « Who's next? », puis les billes qui restent, par rangées de 3
GRID_X = (197, 490, 783)

BG_TOP, BG_BOT = (10, 8, 24), (2, 2, 8)
FILL = (6, 5, 15)
WHITE = (255, 255, 255)
SOFT = (205, 200, 230)
GOLD = (255, 215, 90)
RED = (255, 60, 60)
GREEN = (90, 255, 140)
FRAME_COL = (225, 225, 245)
FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

# Un style par bille : couleurs (cœur, milieu, bord), matière et traînée.
# Seule BLAZE est dessinée pour l'instant (voir HERO_DRAW, plus bas).
STYLES = {
    "BLAZE":      dict(cols=((255, 244, 200), (255, 150, 30), (255, 50, 10)), look="verre fumé, feu vivant dedans", trail="flammes"),
    "FROST":      dict(cols=((240, 252, 255), (90, 205, 255), (30, 90, 220)), look="verre givré, cristaux qui poussent", trail="givre au sol"),
    "VOLT":       dict(cols=((255, 255, 235), (255, 226, 60), (120, 90, 255)), look="verre clair, arc électrique dedans", trail="éclairs en chaîne"),
    "MAGNET":     dict(cols=((255, 230, 235), (255, 70, 110), (60, 90, 255)), look="acier poli, deux pôles rouge et bleu", trail="lignes de champ"),
    "VAMPIRE":    dict(cols=((255, 200, 210), (225, 30, 70), (70, 0, 30)), look="verre rubis, liquide qui tourne", trail="gouttes aspirées"),
    "MIRROR":     dict(cols=((255, 255, 255), (190, 200, 255), (90, 100, 170)), look="chrome à facettes", trail="reflets et doubles"),
    "TANK":       dict(cols=((220, 255, 200), (120, 200, 90), (40, 80, 40)), look="verre épais cerclé de métal", trail="ondes de choc au sol"),
    "BLACK HOLE": dict(cols=((255, 240, 255), (150, 80, 255), (10, 0, 30)), look="sphère noire, anneau de lumière", trail="lumière aspirée"),
    "BLADE":      dict(cols=((255, 255, 255), (235, 240, 250), (120, 140, 170)), look="verre clair, lames d'acier en orbite", trail="arcs de coupe"),
    "LUCKY":      dict(cols=((240, 255, 240), (70, 235, 120), (20, 110, 60)), look="verre vert, symbole du pouvoir tiré", trail="selon le pouvoir"),
}

# Les ennemis : une silhouette et une couleur par type, loin de l'orange de la bille.
KINDS = ["small", "fast", "armor", "bomb", "boss"]
FOES = {
    "small": dict(col=(60, 225, 255), name="SMALL", line=0.20),      # triangle cyan
    "fast":  dict(col=(170, 255, 60), name="FAST", line=0.16),       # flèche vert citron, avec sillage
    "armor": dict(col=(110, 140, 255), name="ARMORED", line=0.22),   # hexagone bleu à double bord
    "bomb":  dict(col=(255, 70, 170), name="BOMBS", line=0.16),      # mine rose à pointes, qui clignote
    "boss":  dict(col=(180, 90, 255), name="BOSS", line=0.075),      # grande roue dentée violette
}


def mix(a, b, q):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * q


def smooth(x, e0, e1):
    q = np.clip((x - e0) / (e1 - e0), 0, 1)
    return q * q * (3 - 2 * q)


def wave_col(w):
    return mix(GOLD, (255, 70, 40), min(1.0, (w - 1) / 9))


# ---------------------------------------------------------------- la partie, image par image
def snap(g):
    foes = np.array([(e.id, KINDS.index(e.kind), e.x, e.y, e.vx, e.vy, e.r, max(0.0, e.hp / e.hp0), e.burn, e.flash,
                      e.age, e.dash) for e in g.foes], float).reshape(-1, 12)
    fl = np.array(getattr(g.power, "fl", []), float).reshape(-1, 4)
    return dict(t=g.t, x=g.x, y=g.y, vx=g.vx, vy=g.vy, r=g.r, hp=g.hp, wave=g.wave, kills=g.kills, foes=foes, fl=fl)


class Show:
    """La partie officielle rejouée, puis tout ce qui en découle pour l'image et le son.
    L'image f montre l'état après f pas de simulation : l'image 0 est le tout début du combat."""

    def __init__(self):
        with open(os.path.join(HERE, "leaderboard.json"), encoding="utf-8") as fh:
            self.board = json.load(fh)
        self.entry = e = next(x for x in self.board["entries"] if x["episode"] == EPISODE)
        self.ball = e["ball"]
        g = ws.Game(self.ball, e["seed"])
        self.hp0 = g.hp0
        snaps = [snap(g)]
        while g.over is None and g.frame < 240 * FPS:
            g.step()
            snaps.append(snap(g))
        self.official = dict(rules=self.board["rules"], wave=e["wave"], kills=e["kills"], seconds=e["seconds"])
        self.result = dict(rules=ws.rules_id(), wave=g.wave, kills=g.kills, seconds=round(g.frame / FPS, 1))
        self.over = g.frame
        for _ in range(int(round(ws.END_HOLD * FPS)) - 1):
            g.step()
            snaps.append(snap(g))
        self.snaps, self.nf = snaps, len(snaps)
        self.D = self.nf / FPS
        self.events = list(g.events)
        self.wave_frames = list(g.wave_frames)
        self.T = np.array([s["t"] for s in snaps])            # horloge de la simulation : s'arrête pendant les pauses
        self.hp = np.array([s["hp"] for s in snaps])
        moving = np.nonzero(self.T > self.T[self.over] + 1e-9)[0]
        self.thaw = int(moving[0]) if len(moving) else self.nf   # fin de la pause de la défaite
        self._visuals()

    def _visuals(self):
        nf, T = self.nf, self.T
        rng = np.random.default_rng(2026)
        acc, kicks = [], []
        self.rings, self.discs, self.popups = [], [], []

        def emit(f, x, y, n, col, vmin, vmax, life, size, kind, white=0.3, drag=3.0, spread=8.0):
            a, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(vmin, vmax, n)
            rgb = np.tile(np.asarray(col, float), (n, 1))
            rgb = rgb + (255 - rgb) * (rng.random(n) * white)[:, None]
            acc.append((np.full(n, T[f]), AX + x * SC + rng.uniform(-spread, spread, n), AY + y * SC + rng.uniform(-spread, spread, n),
                        np.cos(a) * v, np.sin(a) * v, rng.uniform(*life, n), rng.uniform(*size, n), np.full(n, kind), rgb,
                        np.full(n, drag)))

        def ring(f, x, y, col, r0, r1, life, wd):
            self.rings.append((float(T[f]), AX + x * SC, AY + y * SC, col, r0, r1, life, wd))

        seen, self.new_kinds = set(), {}
        for w in range(1, 41):
            fresh = [k for k in ws.wave_def(w) if k not in seen and k != "boss"]
            if fresh and w > 1:
                self.new_kinds[w] = fresh[0]
            seen.update(ws.wave_def(w))
        fr = {k: [] for k in ("wave", "kill", "hurt", "heal")}
        for f, kind, d in self.events:
            if kind in fr:
                fr[kind].append(f)
            if kind == "clash":
                emit(f, d["x"], d["y"], 9, (255, 200, 120), 150, 620, (0.2, 0.45), (2.5, 4.5), 0, white=0.7)
                kicks.append((f, 8 if d["k"] == "boss" else 4 if d["k"] == "armor" else 2.5, 0.0))
            elif kind == "wall":
                emit(f, d["x"], d["y"], 6, (255, 170, 80), 120, 420, (0.2, 0.4), (2, 4), 0, white=0.5)
            elif kind == "ignite":
                emit(f, d["x"], d["y"], 5, (255, 140, 30), 60, 260, (0.3, 0.6), (3, 5), 2)
            elif kind == "spawn":
                col, r = FOES[d["k"]]["col"], ws.ENEMIES[d["k"]]["r"] * SC
                ring(f, d["x"], d["y"], col, 8, r * 1.9, 0.32, 5)
                if d["k"] == "boss":
                    ring(f, d["x"], d["y"], col, 20, 620, 0.7, 12)
                    ring(f, d["x"], d["y"], WHITE, 20, 380, 0.5, 8)
                    kicks.append((f, 16, 0.22))
            elif kind == "kill":
                col, r = FOES[d["k"]]["col"], d["r"] * SC
                if d["k"] == "boss":
                    emit(f, d["x"], d["y"], 170, col, 200, 1300, (0.6, 1.4), (6, 14), 1, spread=50)
                    emit(f, d["x"], d["y"], 110, (255, 220, 160), 300, 1500, (0.5, 1.1), (3, 6), 0, white=0.8, spread=40)
                    ring(f, d["x"], d["y"], WHITE, 40, 900, 0.7, 14)
                    ring(f, d["x"], d["y"], col, 40, 600, 0.6, 10)
                    kicks.append((f, 26, 0.5))
                else:
                    emit(f, d["x"], d["y"], int(8 + r * 0.25), col, 180, 620, (0.3, 0.7), (4, 8), 1, white=0.2)
                    emit(f, d["x"], d["y"], 6, (255, 160, 40), 100, 400, (0.3, 0.6), (3, 5), 2)
                    ring(f, d["x"], d["y"], col, r * 0.6, r * 2.3, 0.28, 5)
                    kicks.append((f, 1.5, 0.0))
            elif kind == "blast":
                r = d["r"] * SC
                self.discs.append((float(T[f]), AX + d["x"] * SC, AY + d["y"] * SC, r, 0.22))
                ring(f, d["x"], d["y"], (255, 190, 225), 20, r, 0.30, 10)
                emit(f, d["x"], d["y"], 44, (255, 120, 190), 300, 1000, (0.25, 0.6), (3, 6), 0, white=0.6)
                kicks.append((f, 9, 0.06))
            elif kind == "hurt":
                emit(f, d["x"], d["y"], int(4 + 2 * d["n"]), (225, 240, 255), 150, 560, (0.3, 0.7), (3, 6), 1, white=0.5)
                kicks.append((f, 3 + 1.6 * d["n"], 0.02 * d["n"]))
            elif kind == "heal":
                emit(f, d["x"], d["y"], 36, GREEN, 80, 420, (0.5, 1.0), (3, 6), 2, spread=30)
                self.popups.append((f, f"+{d['n']:.0f} HP", AX + d["x"] * SC, AY + d["y"] * SC))
            elif kind == "ko":
                emit(f, d["x"], d["y"], 210, (228, 240, 255), 150, 1250, (0.8, 1.8), (5, 13), 1, white=0.6, drag=2.0, spread=34)
                emit(f, d["x"], d["y"], 170, (255, 150, 40), 100, 950, (0.5, 1.4), (3, 7), 2, white=0.4, drag=2.2, spread=30)
                ring(f, d["x"], d["y"], WHITE, 40, 950, 0.8, 14)
                ring(f, d["x"], d["y"], (255, 140, 40), 40, 600, 0.7, 10)
                kicks.append((f, 30, 0.9))
            elif kind == "wave" and f > 0:
                kicks.append((f, 5, 0.04))
        kicks.append((self.over + int(T_SLAM * FPS), 12, 0.0))
        # braises qui s'échappent de la traînée
        for f in range(self.over):
            fl = self.snaps[f]["fl"]
            if len(fl):
                for i in rng.integers(0, len(fl), 2):
                    emit(f, fl[i, 0], fl[i, 1], 1, (255, 170, 50), 20, 120, (0.35, 0.9), (2, 4.5), 2, white=0.4, spread=14)
        c = [np.concatenate([a[j] for a in acc]) for j in range(10)]
        self.p_t, self.p_x, self.p_y, self.p_vx, self.p_vy, self.p_life, self.p_size, self.p_kind, self.p_rgb, self.p_drag = c
        self.p_rot, self.p_rotv = rng.uniform(0, np.pi, len(self.p_t)), rng.uniform(-14, 14, len(self.p_t))
        # tremblement et éclair, image par image
        idx = np.arange(nf)
        self.shake, self.flash = np.zeros(nf), np.zeros(nf)
        for f0, s, fl in kicks:
            d = (idx - f0) / FPS
            on = d >= 0
            self.shake = np.maximum(self.shake, np.where(on, s * np.exp(-9 * np.maximum(d, 0)), 0))
            self.flash = np.maximum(self.flash, np.where(on, fl * np.exp(-6 * np.maximum(d, 0)), 0))
        self.noise = rng.uniform(-1, 1, (nf, 2))

        def since(frames):
            a = np.array(sorted(frames))
            i = np.searchsorted(a, idx, "right") - 1
            return np.where(i >= 0, (idx - a[np.maximum(i, 0)]) / FPS, 99.0)

        self.since_wave, self.since_kill = since(fr["wave"]), since(fr["kill"])
        self.since_hurt, self.since_heal = since(fr["hurt"]), since(fr["heal"] or [10 ** 9])
        # la vie perdue reste un instant en blanc dans la barre
        self.hp_lag = np.zeros(nf)
        lag = self.hp[0]
        for f in range(nf):
            lag = self.hp[f] if self.hp[f] >= lag else lag + (self.hp[f] - lag) * 0.07
            self.hp_lag[f] = lag
        # sens de la course, lissé : la flamme de la bille penche vers l'arrière sans à-coup aux rebonds
        self.lean, cur = np.zeros((nf, 2)), None
        for f, s in enumerate(self.snaps):
            sp = math.hypot(s["vx"], s["vy"]) or 1.0
            v = np.array([-s["vx"] / sp, -s["vy"] / sp])
            cur = v if cur is None else cur + (v - cur) * 0.10
            self.lean[f] = cur
        # boss : arrivée, charges, chute
        self.boss_spawn = [f for f, k, d in self.events if k == "spawn" and d["k"] == "boss"]
        self.boss_kill = [f for f, k, d in self.events if k == "kill" and d["k"] == "boss"]
        self.boss_charge, prev = [], {}
        for f, s in enumerate(self.snaps):
            for row in s["foes"]:
                if row[1] == 4:
                    if prev.get(row[0], 9) < 2.35 <= row[11]:
                        self.boss_charge.append(f)
                    prev[row[0]] = row[11]

    def check(self):
        return self.result == self.official

    def describe(self):
        out = [f"{self.ball}, graine {self.entry['seed']} : vague {self.result['wave']}, {self.result['kills']} éliminations, "
               f"défaite à {self.over / FPS:.2f} s, règles {self.result['rules']}",
               f"durée {self.D:.2f} s, {self.nf} images",
               "  vagues à " + ", ".join(f"{f / FPS:.1f}" for f in self.wave_frames) + " s"]
        if self.boss_spawn:
            out.append("  boss : arrive à " + ", ".join(f"{f / FPS:.1f}" for f in self.boss_spawn) + " s, tombe à "
                       + (", ".join(f"{f / FPS:.1f}" for f in self.boss_kill) or "jamais") + " s")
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
    """coup grave : sinus dont la hauteur tombe de f0 à f1"""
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


PROG = [(0, 3, 7), (-4, 0, 3), (3, 7, 10), (-2, 2, 5)]      # un accord par vague : la mineur, fa, do, sol
BOSS_CHORD = (0, 3, 6)                                      # accord diminué pour les vagues de boss
END_CHORD = (0, 4, 7)                                       # la majeur pour le classement
KEY = 110.0
CEIL = 10 ** (-2 / 20)                                      # plafond du limiteur : -2 dB


def build_audio(sh):
    """renvoie (son stéréo de la durée exacte de la vidéo, mesures de contrôle)"""
    n = sh.nf * SR // FPS
    L, R, low = np.zeros(n), np.zeros(n), np.zeros(n)
    rng = np.random.default_rng(88)
    ko, thaw = sh.over / FPS, sh.thaw / FPS
    tn = np.arange(n) / SR

    def put(buf, sig, t, g=1.0):
        i = int(round(t * SR))
        if i < 0:
            sig, i = sig[-i:], 0
        m = min(len(sig), n - i)
        if m > 0:
            buf[i:i + m] += sig[:m] * g

    def pan(sig, t, g=1.0, x=None):
        p = 0.0 if x is None else float(np.clip(x / ws.AW * 2 - 1, -1, 1)) * 0.5
        put(L, sig, t, g * math.cos((p + 1) * math.pi / 4) * 1.414)
        put(R, sig, t, g * math.sin((p + 1) * math.pi / 4) * 1.414)

    notes = {}

    def note(semi, dur=0.7, dec=6.0):
        if (semi, dur) not in notes:
            notes[semi, dur] = pluck(KEY * 2 ** (semi / 12), dur, dec)
        return notes[semi, dur]

    tinks = [glass(fq, 0.45, 16, j) for j, fq in enumerate((1480, 1760, 1976, 2217, 2637, 2960, 3322, 3951))]
    ticks = [glass(fq, 0.12, 60, 20 + j) for j, fq in enumerate((2794, 3136, 3520, 4186))]
    crack = glass(830, 0.4, 20, 40) + noise(0.4, 55, 1500, 9000, 4)[:int(SR * 0.4)] * 0.8
    thud = sweep(150, 50, 0.22, 16, 30)
    kick = sweep(120, 46, 0.16, 22, 34)
    hat = noise(0.04, 120, 6000, 14000, 3)
    sizz = noise(0.09, 40, 2500, 11000, 5)
    puff = noise(0.16, 22, 500, 3500, 6, attack=0.02)

    # --- feu : souffle grave et crépitements, plus fort à chaque vague, coupé net à la défaite
    wave_t = np.array(sh.wave_frames) / FPS
    lvl = (0.85 + 0.03 * np.searchsorted(wave_t, tn, "right")) * np.clip((ko - tn) / 0.03, 0, 1)
    for buf, s1 in ((L, 31), (R, 32)):
        r = np.random.default_rng(s1)
        roar = band(r.standard_normal(n), 110, 1100)
        slow = band(r.standard_normal(n), 0.4, 6)
        roar = roar / np.abs(roar).max() * (0.75 + 0.25 * slow / np.abs(slow).max())
        imp = (r.random(n) < 34 / SR) * r.uniform(0.25, 1, n) ** 2
        ker = r.standard_normal(260) * np.exp(-np.arange(260) / 45)
        crk = band(np.fft.irfft(np.fft.rfft(imp) * np.fft.rfft(ker, n), n), 1400, 11000)
        buf += (roar * 0.085 + crk / np.abs(crk).max() * 0.11) * lvl

    # --- nappe et ostinato : un accord par vague, et le tempo monte à chaque vague
    chords = []
    for j, t0 in enumerate(wave_t):
        w, t1 = j + 1, (wave_t[j + 1] if j + 1 < len(wave_t) else ko)
        ch = BOSS_CHORD if "boss" in ws.wave_def(w) else PROG[j % 4]
        chords.append(ch)
        m = int((t1 - t0) * SR)
        tt = np.arange(m) / SR
        env = np.minimum(1, tt / 0.08) * np.minimum(1, (t1 - t0 - tt) / 0.08)
        pad = sum(0.6 * np.sin(2 * np.pi * KEY * 2 ** (sm / 12) * tt)
                  + np.sin(2 * np.pi * 2 * KEY * 2 ** (sm / 12) * tt + 0.3 * np.sin(2 * np.pi * 0.7 * tt)) for sm in ch)
        for buf in (L, R):
            put(buf, pad * env, t0, 0.010 + 0.0025 * w)
        step, k = max(0.20, 0.34 - 0.014 * (w - 1)), 0
        while t0 + k * step < t1 - 0.05:
            ts = t0 + k * step
            sm = (ch[0], ch[0], ch[2], ch[0], ch[1], ch[0], ch[2], ch[0] + 12)[k % 8]
            put(low, note(sm, 0.3, 11.0), ts, 0.14 + 0.006 * w)
            pan(note(sm + 24, 0.2, 16.0), ts, 0.05 + 0.004 * w)
            if k % 2 == 0:
                put(low, kick, ts, 0.14 + 0.014 * w)
            if w >= 4 and k % 2 == 1:
                pan(hat, ts, 0.035)
            k += 1

    # --- boss : basse qui tombe à l'arrivée, bourdon tant qu'il vit, coup grave à chaque charge
    for f0 in sh.boss_spawn:
        t0 = f0 / FPS
        t1 = min([f / FPS for f in sh.boss_kill if f > f0] + [ko])
        put(low, sweep(95, 30, 2.4, 1.5, 5, 2.5), t0, 0.62)
        pan(noise(1.2, 3, 80, 600, 9, attack=0.05), t0, 0.2)
        m = int((t1 - t0) * SR)
        tt = np.arange(m) / SR
        drone = np.tanh(2.2 * (np.sin(2 * np.pi * 55 * tt) + 0.5 * np.sin(2 * np.pi * 82.4 * tt))) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * tt))
        put(low, drone * np.minimum(1, tt / 0.4) * np.minimum(1, (t1 - t0 - tt) / 0.05), t0, 0.10)
    for f0 in sh.boss_charge:
        put(low, sweep(120, 38, 0.6, 5, 12, 2.2), f0 / FPS, 0.45)
        pan(noise(0.35, 8, 300, 3000, 12, attack=0.12), f0 / FPS - 0.1, 0.12)

    # --- tout ce que la partie déclenche, à l'image près
    kill_i, ch, same = 0, PROG[0], {}
    for f, kind, d in sh.events:
        t = f / FPS
        if kind == "wave":
            kill_i, ch = 0, chords[d["w"] - 1]
            if f > 0:
                m = int(SR * 0.4)
                q = np.arange(m) / m
                put(L, np.sin(2 * np.pi * np.cumsum(300 + 1100 * q ** 2) / SR) * q ** 2, t - 0.4, 0.06)
                put(R, np.sin(2 * np.pi * np.cumsum(304 + 1100 * q ** 2) / SR) * q ** 2, t - 0.4, 0.06)
            else:                                 # première image : le feu prend d'un coup
                pan(noise(0.7, 5, 300, 4500, 18, attack=0.01), t, 0.22)
            put(low, sweep(180, 50, 0.3, 12), t, 0.30)
            for j, sm in enumerate((ch[0] + 12, ch[2] + 12, ch[0] + 24)):
                pan(pluck(KEY * 2 ** (sm / 12), 0.9, 4.5, 1.3), t + j * 0.01, 0.12)
        elif kind == "clash":
            heavy = {"armor": 1, "boss": 2}.get(d["k"], 0)
            pan(tinks[int(rng.integers(0, 8 - 3 * heavy))], t, 0.27 + 0.06 * heavy, d["x"])
            if heavy:
                put(low, thud, t, 0.25 * heavy)
        elif kind == "wall":
            pan(ticks[int(rng.integers(0, 4))], t, 0.09, d["x"])
        elif kind == "ignite":
            pan(puff, t, 0.05, d["x"])
        elif kind == "kill":
            off = 0.03 * same.get(f, 0)
            same[f] = same.get(f, 0) + 1
            i = kill_i % 16
            i = i if i <= 8 else 16 - i
            kill_i += 1
            pan(note(ch[i % 3] + 12 * (i // 3) + 24), t + off, 0.11, d["x"])
            pan(sizz, t + off, 0.07, d["x"])
            if d["k"] == "boss":
                put(low, sweep(160, 36, 1.8, 2.2, 14, 2.5), t, 0.66)
                pan(noise(1.5, 2.8, 1500, 15000, 11), t, 0.34)
                for j, sm in enumerate((0, 7, 12, 16, 19, 24, 28)):
                    pan(pluck(2 * KEY * 2 ** (sm / 12), 2.4, 1.8, 1.6), t + j * 0.012, 0.13)
        elif kind == "blast":
            put(low, sweep(140, 45, 0.5, 9, 22, 2.0), t, 0.42)
            pan(noise(0.4, 9, 200, 5000, 8), t, 0.30, d["x"])
        elif kind == "hurt":
            pan(crack, t, min(0.36, 0.10 + 0.03 * d["n"]), d["x"])
            put(low, thud, t, min(0.6, 0.10 + 0.06 * d["n"]))
        elif kind == "heal":
            for j, sm in enumerate((12, 16, 19, 24)):
                pan(pluck(2 * KEY * 2 ** (sm / 12), 0.8, 5, 1.2), t + 0.08 + j * 0.07, 0.11)
        elif kind == "ko":
            pan(glass(700, 0.5, 14, 50), t, 0.5)
            put(low, thud, t, 0.6)
    # --- défaite : silence pendant la pause, puis le verre éclate et le feu s'éteint
    for j in range(38):
        pan(tinks[j % 8], thaw + float(rng.exponential(0.12)), float(rng.uniform(0.08, 0.22)), float(rng.uniform(0, ws.AW)))
    pan(noise(1.2, 4, 1500, 14000, 15), thaw, 0.30)
    put(low, sweep(130, 32, 1.8, 2.2, 10, 2.2), thaw, 0.60)
    pan(noise(1.6, 2.5, 800, 6000, 16, attack=0.1), thaw, 0.10)
    # --- classement
    pan(noise(0.5, 6, 400, 5000, 14, attack=0.2), ko + T_BOARD, 0.08)
    put(low, sweep(170, 45, 0.8, 5, 18, 2.0), ko + T_SLAM, 0.50)
    for j, sm in enumerate((0, 7, 12, 16, 19, 24)):
        pan(pluck(2 * KEY * 2 ** (sm / 12), 2.4, 1.8, 1.5), ko + T_SLAM + j * 0.012, 0.13)
    for j, sm in enumerate((7, 12, 14)):
        pan(pluck(4 * KEY * 2 ** (sm / 12), 1.2, 3.5, 1.2), ko + T_NEXT + j * 0.14, 0.14)

    # --- fin : la musique reprend avec le classement et tient jusqu'à la dernière image
    t0 = ko + T_BOARD
    m = n - int(t0 * SR)
    tt = np.arange(m) / SR
    pad = sum(0.6 * np.sin(2 * np.pi * KEY * 2 ** (sm / 12) * tt)
              + np.sin(2 * np.pi * 2 * KEY * 2 ** (sm / 12) * tt + 0.3 * np.sin(2 * np.pi * 0.7 * tt)) for sm in END_CHORD)
    for buf in (L, R):
        put(buf, pad * np.minimum(1, tt / 0.3), t0, 0.030)
    k, e = 0, END_CHORD
    while t0 + k * 0.28 < sh.D:
        ts = t0 + k * 0.28
        sm = (e[0], e[2], e[1], e[2], e[0] + 12, e[2], e[1], e[2])[k % 8]
        put(low, note(sm, 0.3, 11.0), ts, 0.24)
        pan(note(sm + 24, 0.2, 16.0), ts, 0.10)
        if k % 2 == 0:
            put(low, kick, ts, 0.27)
        else:
            pan(hat, ts, 0.045)
        k += 1

    low = np.tanh(low)                            # les gros coups graves sont arrondis, jamais écrêtés
    ir_len = int(SR * 1.2)
    m, tt = n + ir_len, np.arange(ir_len) / SR
    chans = []
    for buf, s1 in ((L, 7), (R, 8)):              # réverbération légère, les graves restent secs
        ir = np.zeros(m)
        ir[:ir_len] = np.random.default_rng(s1).standard_normal(ir_len) * np.exp(-tt * 6) * 0.02
        ir[0] = 1.0
        chans.append(np.fft.irfft(np.fft.rfft(buf, m) * np.fft.rfft(ir), m)[:n] + low)
    st = np.stack(chans, 1)
    st *= np.minimum(1, (n - np.arange(n)) / (0.005 * SR))[:, None]   # 5 ms, moins d'une image : seulement contre le clic final
    # la pause de la défaite : le son tombe presque à zéro, puis le verre éclate
    st *= np.interp(tn, [ko + 0.05, ko + 0.14, thaw - 0.004, thaw], [1, 0.05, 0.05, 1])[:, None]
    bounds = list(wave_t) + [ko]

    def lin(a, b):
        return math.sqrt(float(np.mean(st[int(a * SR):int(b * SR)] ** 2))) + 1e-12

    # les premières vagues au niveau de la vague 4 : gain mesuré sur le mixage, glissé en 60 ms aux arrivées de vague
    ref = min(3, len(wave_t) - 1)
    gains = [float(np.clip(lin(bounds[ref], bounds[ref + 1]) / lin(bounds[j], bounds[j + 1]), 1.0, 2.0)) for j in range(ref)] + [1.0]
    xs, ys = [0.0], [gains[0]]
    for j in range(1, ref + 1):
        xs += [bounds[j] - 0.03, bounds[j] + 0.03]
        ys += [gains[j - 1], gains[j]]
    st *= np.interp(tn, xs, ys)[:, None]
    thr = float(np.abs(st).max()) * 10 ** (-6 / 20)   # au plus 6 dB de réduction, sur les plus gros coups seulement
    st, gmin, active = limiter(st, thr)
    st *= CEIL / thr                              # crête à -2 dB : aucune saturation

    def rms(a, b):
        return 20 * math.log10(lin(a, b))

    info = {"peak": float(np.abs(st).max()), "clipped": int((np.abs(st) >= 0.999).sum()),
            "limit_db": 20 * math.log10(gmin), "limit_active": active, "rms": rms(0, sh.D), "first_second": rms(0, 1),
            "waves": [rms(bounds[j], bounds[j + 1]) for j in range(len(wave_t))],
            "pause": rms(ko + 0.16, thaw - 0.02), "end": rms(ko + T_NEXT, sh.D), "last": rms(sh.D - 0.5, sh.D)}
    return st, info


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.round(st * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- rendu
G = {}
PLUS = skia.BlendMode.kPlus


def C(rgb, a=255):
    return skia.Color(int(min(255, max(0, rgb[0]))), int(min(255, max(0, rgb[1]))), int(min(255, max(0, rgb[2]))),
                      int(min(255, max(0, a))))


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


def text(c, s, x, y, size, col=WHITE, outline=7, scale=1.0, alpha=1.0, align=0, hollow=False):
    """texte à contour noir, centré en hauteur sur y ; align : 0 centré sur x, -1 x à gauche, 1 x à droite"""
    if alpha <= 0.003:
        return 0.0
    f = font(size)
    key = ("path", s, round(size, 2))
    if key not in G:                             # le texte devient un tracé : mêmes contours sur tous les systèmes
        glyphs = f.textToGlyphs(s)
        path, px = skia.Path(), 0.0
        for gid, adv in zip(glyphs, f.getWidths(glyphs)):
            gp = f.getPath(gid)
            if gp is not None:
                path.addPath(gp, px, 0)
            px += adv
        G[key] = (path, px, f.getMetrics().fCapHeight)
    path, w, cap = G[key]
    c.save()
    c.translate(x, y)
    c.scale(scale, scale)
    c.translate(-w / 2 if align == 0 else 0.0 if align < 0 else -w, cap / 2)
    if hollow:                                   # lettres creuses : seulement le trait, on voit à travers
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha), Style=skia.Paint.kStroke_Style,
                                    StrokeWidth=outline, StrokeJoin=skia.Paint.kRound_Join))
    else:
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C((0, 0, 0), 255 * alpha), Style=skia.Paint.kStroke_Style,
                                    StrokeWidth=outline * 2, StrokeJoin=skia.Paint.kRound_Join))
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
    c.restore()
    return w * scale


def poly(pts):
    p = skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    p.close()
    return p


def ngon(n, r, r2=None):
    m = n * (2 if r2 else 1)
    return poly([(math.cos(2 * math.pi * j / m) * (r2 if r2 and j % 2 else r),
                  math.sin(2 * math.pi * j / m) * (r2 if r2 and j % 2 else r)) for j in range(m)])


def init():
    sh = Show()
    G.clear()
    G.update(sh=sh, face=load_face())
    disc = skia.Path()
    disc.addCircle(0, 0, 0.74)
    G["shape"] = {"small": ngon(3, 1.25), "fast": poly([(1.45, 0), (-0.95, 0.8), (-0.4, 0), (-0.95, -0.8)]),
                  "armor": ngon(6, 1.1), "bomb": disc, "boss": ngon(12, 1.07, 0.86)}
    rng = np.random.default_rng(3)
    cracks = []                                  # fêlures du verre : lignes brisées du bord vers le centre
    for j in range(7):
        a, r, pts = j * 2.399 + 0.5, 0.98, []
        for _ in range(5):
            pts.append((math.cos(a) * r, math.sin(a) * r))
            a += rng.uniform(-0.5, 0.5)
            r -= rng.uniform(0.14, 0.26)
        cracks.append(pts)
    G["cracks"] = cracks
    # fond : dégradé presque noir, un peu plus sombre sur les bords
    ys, xs = np.mgrid[0:H, 0:W]
    q = (ys / H)[:, :, None]
    bg = np.array(BG_TOP)[None, None, :] * (1 - q) + np.array(BG_BOT)[None, None, :] * q
    r2 = ((xs - CX) / (W * 0.75)) ** 2 + ((ys - H / 2) / (H * 0.75)) ** 2
    bg = bg * (1 - 0.45 * np.clip(r2, 0, 1))[:, :, None]
    G["bg"] = np.concatenate([np.round(bg[:, :, ::-1]), np.full((H, W, 1), 255.0)], 2).astype(np.uint8)
    qy, qx = np.mgrid[0:H // 4, 0:W // 4] * 4 + 2
    G["amb"] = np.exp(-(((qx - CX) / 520) ** 2 + ((qy - (AY + AHP / 2)) / 620) ** 2))[:, :, None]
    G["scene"] = np.zeros((H, W, 4), np.uint8)
    G["out"] = np.zeros((H, W, 4), np.uint8)
    # l'ordre des octets (B, V, R, A) est imposé : l'ordre par défaut de skia dépend du système
    fmt = dict(colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    G["s_scene"], G["s_out"] = skia.Surface(G["scene"], **fmt), skia.Surface(G["out"], **fmt)
    # flou du halo : deux gaussiennes (serrée et large) appliquées dans le domaine de Fourier
    fy, fx = np.fft.fftfreq(H // 4)[:, None], np.fft.rfftfreq(W // 4)[None, :]
    f2 = fx * fx + fy * fy
    G["blur"] = (0.55 * np.exp(-2 * np.pi ** 2 * 2.4 ** 2 * f2) + 0.38 * np.exp(-2 * np.pi ** 2 * 10.0 ** 2 * f2))[:, :, None]
    # l'éclair des gros chocs reste dans l'arène : le titre et les compteurs gardent leur fond noir
    inside = (np.clip((qx - AX) / 24, 0, 1) * np.clip((AX + AWP - qx) / 24, 0, 1)
              * np.clip((qy - AY) / 24, 0, 1) * np.clip((AY + AHP - qy) / 24, 0, 1))
    G["flash_q"] = inside[:, :, None] * np.sqrt(G["amb"])
    # feu de la bille : grille de calcul et bruit lisse périodique
    n = 96
    gy, gx = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    G["fire_xy"], G["fire_cache"] = (gx, gy), {}
    ky, kx = np.fft.fftfreq(128)[:, None] * 128, np.fft.rfftfreq(128)[None, :] * 128
    nz = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(5).standard_normal((128, 128)))
                       * np.exp(-(kx * kx + ky * ky) / (2 * 3.2 ** 2)), s=(128, 128))
    G["fire_nz"] = (nz - nz.min()) / (nz.max() - nz.min())
    G["sampling"], G["plus"] = skia.SamplingOptions(skia.FilterMode.kLinear), skia.Paint(BlendMode=PLUS)


def tongue(c, bx, by, tx, ty, w, col, alpha):
    """une langue de flamme : goutte lumineuse de la base (bx, by) à la pointe (tx, ty)"""
    dx, dy = tx - bx, ty - by
    ln = math.hypot(dx, dy) or 1.0
    ux, uy = dx / ln, dy / ln
    px, py, h = -uy, ux, w / 2
    p = skia.Path()
    p.moveTo(bx + px * h, by + py * h)
    p.cubicTo(bx + px * h * 1.15 + ux * ln * 0.45, by + py * h * 1.15 + uy * ln * 0.45,
              tx + px * h * 0.18 - ux * ln * 0.25, ty + py * h * 0.18 - uy * ln * 0.25, tx, ty)
    p.cubicTo(tx - px * h * 0.18 - ux * ln * 0.25, ty - py * h * 0.18 - uy * ln * 0.25,
              bx - px * h * 1.15 + ux * ln * 0.45, by - py * h * 1.15 + uy * ln * 0.45, bx - px * h, by - py * h)
    p.cubicTo(bx - px * h - ux * h * 1.2, by - py * h - uy * h * 1.2, bx + px * h - ux * h * 1.2, by + py * h - uy * h * 1.2,
              bx + px * h, by + py * h)
    c.drawPath(p, skia.Paint(AntiAlias=True, Color=C(col, alpha), BlendMode=PLUS))


def glow_dot(c, x, y, r, col, alpha, col2=None):
    p = skia.Paint(AntiAlias=True, BlendMode=PLUS)
    p.setShader(skia.GradientShader.MakeRadial((x, y), r, [C(col, alpha), C(col if col2 is None else col2, 0)]))
    c.drawCircle(x, y, r, p)


def tex(nz, u, v):
    """bruit périodique lisse, lu en (u, v) quelconques (1 = une tuile)"""
    m = nz.shape[0]
    u, v = (u % 1.0) * m, (v % 1.0) * m
    a, b = u - np.floor(u), v - np.floor(v)
    i, j = np.floor(u).astype(int) % m, np.floor(v).astype(int) % m
    i1, j1 = (i + 1) % m, (j + 1) % m
    return (nz[j, i] * (1 - a) + nz[j, i1] * a) * (1 - b) + (nz[j1, i] * (1 - a) + nz[j1, i1] * a) * b


def fire_image(t):
    """le feu de la bille : une seule flamme qui serpente, creusée par un bruit qui monte, du rouge sombre au blanc"""
    key, cache = round(t, 4), G["fire_cache"]
    if key not in cache:
        if len(cache) > 3:
            cache.clear()
        (x, y), nz = G["fire_xy"], G["fire_nz"]
        h = np.clip((0.78 - y) / 1.62, 0, 1)                     # 0 au pied de la flamme, 1 à la pointe
        axis = (0.22 * np.sin(y * 2.3 - t * 3.3) + 0.12 * np.sin(y * 4.6 + t * 4.7 + 1.3)) * h
        turb = 0.62 * tex(nz, x * 0.20 + 0.05 * math.sin(t * 0.9), y * 0.20 + t * 0.34) \
            + 0.38 * tex(nz, x * 0.45 + 0.37 - t * 0.05, y * 0.45 + t * 0.62 + 0.2)
        body = np.clip(1 - ((x - axis) / (0.86 * (1 - h) ** 0.85 + 0.03)) ** 2, 0, 1)
        foot = 0.55 + 0.45 * smooth(0.98 - y, 0.0, 0.5)             # le pied reste orangé : le cœur blanc est plus haut
        i = np.clip(body ** 1.15 * (1.0 - 0.6 * h) * foot + (turb - 0.5) * (0.5 + 0.9 * h) * body ** 0.25, 0, 1)
        arr = np.empty(i.shape + (4,), np.uint8)                 # B, V, R, A : l'ordre est imposé, comme partout
        arr[:, :, 2] = smooth(i, 0.04, 0.42) * 255
        arr[:, :, 1] = smooth(i, 0.26, 0.86) ** 1.15 * 255
        arr[:, :, 0] = smooth(i, 0.72, 1.0) * 215
        arr[:, :, 3] = 255
        cache[key] = skia.Image.fromarray(arr, colorType=skia.kBGRA_8888_ColorType)
    return cache[key]


def draw_blaze(c, x, y, r, t, lean=(0.0, 0.0), hurt=0.0, cracks=0, white=0.0):
    """BLAZE : bille de verre fumé avec du feu vivant à l'intérieur. Ni œil ni visage."""
    c.save()
    c.translate(x, y)
    c.drawCircle(0, 0, r + 1.5, skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 130), Style=skia.Paint.kStroke_Style, StrokeWidth=3))
    clip = skia.Path()
    clip.addCircle(0, 0, r)
    c.save()
    c.clipPath(clip, skia.ClipOp.kIntersect, True)
    body = skia.Paint(AntiAlias=True)
    body.setShader(skia.GradientShader.MakeRadial((0, r * 0.25), r * 1.25, [C((120, 40, 8)), C((46, 12, 6)), C((14, 4, 8))], [0.0, 0.55, 1.0]))
    c.drawCircle(0, 0, r, body)
    c.save()                                     # le feu, penché vers l'arrière de la course
    c.rotate(math.degrees(math.atan2(0.55 * lean[0], 1 - 0.55 * lean[1])))
    glow_dot(c, 0, r * 0.45, r * 0.85, (255, 150, 50), 110, (255, 70, 10))
    c.drawImageRect(fire_image(t), skia.Rect.MakeLTRB(-r, -r, r, r), G["sampling"], G["plus"])
    c.restore()
    edge = skia.Paint(AntiAlias=True)            # le bord de la sphère s'assombrit : volume du verre
    edge.setShader(skia.GradientShader.MakeRadial((0, 0), r, [C((0, 0, 0), 0), C((0, 0, 0), 0), C((0, 0, 10), 175)], [0.0, 0.62, 1.0]))
    c.drawCircle(0, 0, r, edge)
    if cracks:
        cp = skia.Paint(AntiAlias=True, Color=C(WHITE, 215), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.6, r * 0.045),
                        StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap)
        for pts in G["cracks"][:cracks]:
            p = skia.Path()
            p.moveTo(pts[0][0] * r, pts[0][1] * r)
            for q in pts[1:]:
                p.lineTo(q[0] * r, q[1] * r)
            c.drawPath(p, cp)
    if hurt > 0.01:
        c.drawCircle(0, 0, r, skia.Paint(AntiAlias=True, Color=C((255, 90, 70), 170 * hurt)))
    if white > 0.01:
        c.drawCircle(0, 0, r, skia.Paint(AntiAlias=True, Color=C(WHITE, 255 * white)))
    c.restore()
    rim = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.0, r * 0.055))
    rim.setShader(skia.GradientShader.MakeLinear([(-r, -r), (r, r)], [C((255, 246, 228)), C((255, 140, 50), 170), C((255, 205, 150), 235)]))
    c.drawCircle(0, 0, r - 1.5, rim)
    c.save()                                     # reflet principal, en haut à gauche
    c.rotate(-38)
    hl = skia.Paint(AntiAlias=True, Color=C(WHITE, 220))
    hl.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, r * 0.045))
    c.drawOval(skia.Rect.MakeLTRB(-r * 0.30, -r * 0.82, r * 0.30, -r * 0.54), hl)
    c.restore()
    c.drawArc(skia.Rect.MakeLTRB(-r * 0.8, -r * 0.8, r * 0.8, r * 0.8), 15, 50, False,
              skia.Paint(AntiAlias=True, Color=C(WHITE, 95), Style=skia.Paint.kStroke_Style, StrokeWidth=r * 0.07,
                         StrokeCap=skia.Paint.kRound_Cap))
    c.restore()


HERO_DRAW = {"BLAZE": draw_blaze}                # les autres billes : style prévu dans STYLES, dessin à écrire


def draw_trail(c, fl, t, fade):
    """traînée de flammes : chaque point de la simulation est une flamme qui vacille, du blanc au rouge sombre"""
    if not len(fl) or fade <= 0.01:
        return
    heat = np.clip(1 - fl[:, 2] / fl[:, 3], 0, 1)             # 1 = flamme neuve, 0 = éteinte
    ph = np.round((t - fl[:, 2]) / 0.025) * 2.399963           # identité stable de chaque flamme
    x, y = AX + fl[:, 0] * SC, AY + fl[:, 1] * SC
    flick = 0.80 + 0.20 * np.sin(t * 17 + ph * 3.1) * np.sin(t * 9.3 + ph)
    rad = (21 + 25 * heat ** 0.7) * flick
    jx, jy = np.sin(t * 6.1 + ph) * (2 + 5 * (1 - heat)), np.cos(t * 5.3 + ph * 1.7) * (2 + 5 * (1 - heat))
    lick = (20 + 36 * heat) * (0.6 + 0.4 * np.sin(t * 11 + ph * 2))
    la = ph * 5 + np.sin(t * 4 + ph) * 0.8
    for i in range(len(fl)):
        h = float(heat[i])
        px, py = float(x[i] + jx[i]), float(y[i] + jy[i])
        glow_dot(c, px, py, float(rad[i]), mix((255, 36, 8), (255, 150, 40), h), (60 + 110 * h ** 0.6) * fade)
        if h > 0.55:
            glow_dot(c, float(x[i]), float(y[i]), float(rad[i]) * 0.45, (255, 232, 150), 175 * (h - 0.55) / 0.45 * fade)
        if i % 2 == 0 and h > 0.12:
            ln = float(lick[i])
            tongue(c, px, py, px + math.cos(la[i]) * ln, py + math.sin(la[i]) * ln, 11 + 12 * h, mix((255, 60, 10), (255, 190, 60), h), 150 * h * fade)


def draw_foe(c, row, hx, hy, t):
    uid, kind = int(row[0]), KINDS[int(row[1])]
    x, y, r = AX + row[2] * SC, AY + row[3] * SC, row[6] * SC
    hpq, burn, flash, age, dash = row[7], row[8], row[9], row[10], row[11]
    look = FOES[kind]
    col = np.asarray(look["col"], float)
    grow = min(1.0, age / 0.3)
    sc = r * (1 - (1 - grow) ** 3) * (1 + 0.25 * math.sin(grow * math.pi))      # arrive en grossissant
    if sc < 1:
        return
    to_hero = math.atan2(hy - y, hx - x)
    if kind == "small":
        ang = to_hero
    elif kind == "fast":
        ang = math.atan2(row[5], row[4]) if math.hypot(row[4], row[5]) > 40 else to_hero
    elif kind == "armor":
        ang = uid * 0.7 + t * 0.6
    elif kind == "bomb":
        ang = uid + t * 2.2
    else:
        ang = t * 0.7
    charge, rush = kind == "boss" and 2.0 < dash < 2.35, kind == "boss" and dash >= 2.35
    lit = min(1.0, flash * 0.9 + (0.75 if charge else 0.0))
    line = mix(col if not rush else (255, 90, 110), WHITE, lit)
    dark = mix(col * 0.22, WHITE, lit * 0.8)
    path = G["shape"][kind]
    if burn > 0:
        glow_dot(c, x, y, r * 1.9, (255, 110, 20), 55 if kind == "boss" else 120, (255, 60, 0))
    if kind == "fast" or rush:                   # sillage : deux copies qui s'effacent derrière
        for j in (2, 1):
            c.save()
            c.translate(x - row[4] * SC * 0.024 * j, y - row[5] * SC * 0.024 * j)
            c.rotate(math.degrees(ang))
            c.scale(sc, sc)
            c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 95 / j)))
            c.restore()
    c.save()
    c.translate(x, y)
    c.rotate(math.degrees(ang))
    c.scale(sc, sc)
    stroke = skia.Paint(AntiAlias=True, Color=C(line), Style=skia.Paint.kStroke_Style, StrokeWidth=look["line"],
                        StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap)
    if kind == "bomb":
        for j in range(8):
            a = j * math.pi / 4
            c.drawLine(math.cos(a) * 0.7, math.sin(a) * 0.7, math.cos(a) * 1.22, math.sin(a) * 1.22, stroke)
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(mix(dark, mix(col, WHITE, 0.4), 0.15 + 0.85 * (0.5 + 0.5 * math.sin(t * 16 + uid))))))
        c.drawPath(path, stroke)
    elif kind == "fast":
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(mix(col * 0.75, WHITE, lit))))
        c.drawPath(path, stroke)
    else:
        c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(dark)))
        c.drawPath(path, stroke)
        fill = skia.Paint(AntiAlias=True, Color=C(line))
        if kind == "small":
            c.scale(0.42, 0.42)
            c.drawPath(path, fill)
        elif kind == "armor":                    # double bord, et un cœur qui rétrécit avec la vie
            c.save()
            c.scale(0.74, 0.74)
            stroke.setStrokeWidth(0.09)
            stroke.setColor(C(mix(line, WHITE, 0.45)))
            c.drawPath(path, stroke)
            c.restore()
            k = 0.22 + 0.30 * hpq
            c.scale(k, k)
            c.drawPath(path, fill)
        else:                                    # boss : hexagone qui tourne à l'envers, cœur qui rétrécit avec la vie
            c.rotate(-math.degrees(ang) * 2.3)
            c.save()
            c.scale(0.52, 0.52)
            stroke.setStrokeWidth(0.16)
            c.drawPath(G["shape"]["armor"], stroke)
            c.restore()
            k = 0.40 * (0.25 + 0.75 * hpq)
            c.scale(k, k)
            c.drawPath(G["shape"]["armor"], fill)
    c.restore()
    if burn > 0:                                 # il brûle : flammes par-dessus (petites et légères sur le boss)
        big = kind == "boss"
        n, k, al = (5, 0.40, 0.45) if big else (3, 1.0, 1.0)
        for j in range(n):
            ph = uid * 1.7 + j * 2.1
            bx = x + (j - (n - 1) / 2) * r * (0.34 if big else 0.45)
            by = y + r * ((0.30 - 0.35 * (j % 2)) if big else 0.15)
            h = r * k * (1.15 + 0.35 * math.sin(t * 13 + ph)) * (1.25 if j == n // 2 else 0.9)
            sway = math.sin(t * 8 + ph) * r * 0.25 * k
            tongue(c, bx, by, bx + sway, by - h, r * 0.62 * k, (255, 80, 12), 170 * al)
            tongue(c, bx, by, bx + sway * 0.7, by - h * 0.62, r * 0.38 * k, (255, 200, 60), 200 * al)
    if kind == "boss":                           # sa vie, au-dessus de lui
        bw, by = r * 1.7, max(AY + 18, y - r - 52)
        box = skia.Rect.MakeLTRB(x - bw / 2, by, x + bw / 2, by + 32)
        c.drawRRect(skia.RRect.MakeRectXY(box, 12, 12), skia.Paint(AntiAlias=True, Color=C((0, 0, 0), 210)))
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x - bw / 2 + 4, by + 4, x - bw / 2 + 4 + (bw - 8) * hpq, by + 28), 8, 8),
                    skia.Paint(AntiAlias=True, Color=C(mix(col, WHITE, 0.35))))


def draw_particles(c, sh, f):
    age = sh.T[f] - sh.p_t
    idx = np.nonzero((age > 0) & (age < sh.p_life))[0]
    if not len(idx):
        return
    a, k = age[idx], sh.p_drag[idx]
    e = np.exp(-k * a)
    q = 1 - a / sh.p_life[idx]
    x, y = sh.p_x[idx] + sh.p_vx[idx] * (1 - e) / k, sh.p_y[idx] + sh.p_vy[idx] * (1 - e) / k
    vx, vy = sh.p_vx[idx] * e, sh.p_vy[idx] * e
    kind, size, rgb = sh.p_kind[idx], sh.p_size[idx], sh.p_rgb[idx]
    ang = sh.p_rot[idx] + sh.p_rotv[idx] * a
    spd = np.hypot(vx, vy) + 1e-6
    ln = np.clip(spd * 0.03, 4, 40)
    p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, BlendMode=PLUS, StrokeCap=skia.Paint.kRound_Cap)
    dot = skia.Paint(AntiAlias=True, BlendMode=PLUS)
    for j in range(len(idx)):
        xj, yj = float(x[j]), float(y[j])
        if kind[j] == 0:                         # étincelle : trait dans le sens du mouvement
            p.setColor(C(rgb[j] * min(1.0, q[j] * 1.6)))
            p.setStrokeWidth(float(size[j]) * 0.6 + 1)
            c.drawLine(xj, yj, xj - float(vx[j] / spd[j] * ln[j]), yj - float(vy[j] / spd[j] * ln[j]), p)
        elif kind[j] == 1:                       # éclat : petit bâton qui tourne
            hx, hy = math.cos(ang[j]) * size[j] * 1.15, math.sin(ang[j]) * size[j] * 1.15
            p.setColor(C(rgb[j] * min(1.0, q[j] * 1.8) * 0.95))
            p.setStrokeWidth(float(size[j]) * 0.9)
            c.drawLine(xj - hx, yj - hy, xj + hx, yj + hy, p)
        else:                                    # braise
            dot.setColor(C(rgb[j] * q[j]))
            c.drawCircle(xj, yj, float(size[j]) * (0.5 + 0.5 * q[j]), dot)


def draw_banner(c, sh, w, a):
    """annonce d'une vague, en grand dans l'arène, sous les combattants"""
    boss = "boss" in ws.wave_def(w)
    dur = 1.0 if boss else 1.15
    if a >= dur:
        return
    al = min(1.0, a / 0.06) * float(1 - smooth(a, dur - 0.35, dur))
    y = AY + 230
    if boss:                                     # lettres creuses : une seconde, et le combat reste visible à travers
        text(c, "BOSS", CX, y, 210, mix(FOES["boss"]["col"], WHITE, 0.35 + 0.35 * math.sin(a * 30)), 7,
             1 + 0.3 * math.exp(-10 * a), al * 0.85, hollow=True)
    else:
        text(c, f"WAVE {w}", CX, y, 160, wave_col(w), 9, 1 + 0.6 * math.exp(-10 * a), al * 0.92)
        new = sh.new_kinds.get(w)
        if new:
            text(c, "+ " + FOES[new]["name"], CX, y + 140, 76, FOES[new]["col"], 7, 1.0, al * 0.92)


def draw_hud(c, sh, f, s, tk):
    """toujours visibles pendant le combat, hors des zones de TikTok : le titre, la vague en gros, la vie, les éliminations"""
    alpha = 1.0 if tk <= 0 else float(1 - smooth(tk, T_BOARD - 0.1, T_BOARD + 0.25))   # ils laissent la place au classement
    if alpha <= 0.003:
        return
    if alpha < 0.995:
        c.saveLayer(skia.Rect.MakeLTRB(0, 140, W, 592), skia.Paint(Color=skia.Color(255, 255, 255, int(255 * alpha))))
    wave, hp, ratio = s["wave"], s["hp"], s["hp"] / sh.hp0
    aw, ak, ah, ae = (float(v[f]) for v in (sh.since_wave, sh.since_kill, sh.since_hurt, sh.since_heal))
    text(c, "How many waves", CX, 196, 64, WHITE, 7)
    text(c, "can it survive?", CX, 280, 92, GOLD, 8, 1 + (0.06 * math.exp(-7 * aw) if wave > 1 else 0.0))
    pop = 0.38 * math.exp(-6 * aw) if wave > 1 else 0.0
    if tk >= 0:
        pop = max(pop, 0.3 * math.exp(-5 * tk))
    w1, w2 = font(84).measureText("WAVE"), font(150).measureText(str(wave))
    x0 = CX - (w1 + 28 + w2) / 2
    text(c, "WAVE", x0 + w1 / 2, 446, 84, WHITE, 8)
    text(c, str(wave), x0 + w1 + 28 + w2 / 2, 422, 150, mix(wave_col(wave), WHITE, min(1.0, pop * 2.5)), 9, 1 + pop)
    # la vie : barre verte, puis jaune, puis rouge ; ce qui vient d'être perdu reste blanc un instant
    x0, x1, y0, y1 = 50, 640, 518, 574
    full = x1 - x0 - 8
    low = ratio < 0.3 and tk < 0
    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0, y0, x1, y1), 14, 14), skia.Paint(AntiAlias=True, Color=C((16, 12, 30))))
    lag = float(sh.hp_lag[f]) / sh.hp0
    if lag > ratio + 0.004 and full * lag > 12:
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0 + 4, y0 + 4, x0 + 4 + max(12, full * lag), y1 - 4), 10, 10),
                    skia.Paint(AntiAlias=True, Color=C(WHITE, 215)))
    col = mix(RED, GOLD, ratio / 0.3) if ratio < 0.3 else mix(GOLD, GREEN, min(1.0, (ratio - 0.3) / 0.3))
    col = mix(col, WHITE, max(0.7 * math.exp(-12 * ah), 0.8 * math.exp(-5 * ae)))
    if ratio > 0:
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0 + 4, y0 + 4, x0 + 4 + max(12, full * ratio), y1 - 4), 10, 10),
                    skia.Paint(AntiAlias=True, Color=C(col)))
    edge = mix(WHITE, RED, 0.5 + 0.5 * math.sin(f / FPS * 14)) if low else WHITE
    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0, y0, x1, y1), 14, 14),
                skia.Paint(AntiAlias=True, Color=C(edge, 235 if low else 150), Style=skia.Paint.kStroke_Style, StrokeWidth=4 if low else 3))
    text(c, f"{sh.ball} {math.ceil(hp - 1e-6)}", (x0 + x1) / 2, (y0 + y1) / 2, 38, WHITE, 5, 1 + 0.25 * math.exp(-10 * ah))
    text(c, "KILLS", 722, 548, 38, SOFT, 5)
    text(c, str(s["kills"]), 862, 546, 62, WHITE, 6, 1 + 0.22 * math.exp(-14 * ak))
    if alpha < 0.995:
        c.restore()


def pastille(c, x, y, r, cols, alpha=1.0):
    """un rond à la couleur d'une bille (STYLES) : pour celles qui ne sont pas encore dessinées"""
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial((x - r * 0.25, y - r * 0.3), r * 1.25,
                                               [C(mix(cols[1], cols[0], 0.55), 255 * alpha), C(cols[1], 255 * alpha),
                                                C(mix(cols[1], cols[2], 0.6), 255 * alpha)], [0.0, 0.5, 1.0]))
    c.drawCircle(x, y, r, p)
    c.drawCircle(x, y, r, skia.Paint(AntiAlias=True, Color=C(mix(cols[1], WHITE, 0.55), 230 * alpha),
                                     Style=skia.Paint.kStroke_Style, StrokeWidth=3))


def draw_board(c, sh, tk, t):
    """fin : le classement prend la place du titre et des compteurs, la bille tombe à sa place,
    puis « Who's next? » et les billes qui restent. Tout tient hors des zones de TikTok."""
    a = float(smooth(tk, T_BOARD - 0.05, T_BOARD + 0.45))
    if a <= 0:
        return
    c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Color=C((2, 2, 8), 225 * a)))
    text(c, "LEADERBOARD", CX, BOARD_Y, 76, WHITE, 8, 1.0, a)
    rows = sorted(sh.board["entries"], key=lambda e: (-e["wave"], -e["kills"]))
    mine = rows.index(sh.entry)
    qn = tk - T_NEXT
    for i in range(5):
        y = ROW_Y + ROW_DY * i
        ai = a * float(smooth(tk, T_BOARD + 0.08 * i, T_BOARD + 0.4 + 0.08 * i))
        e = rows[i] if i < len(rows) else None
        q = (tk - (T_SLAM - 0.35)) / 0.35 if i == mine else 1.0       # la ligne du jour tombe à sa place
        box = skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(110, y - 54, 870, y + 54), 22, 22)
        if e is None or q < 1:                   # place vide
            wait = 0.5 + 0.5 * math.sin(qn * 5 - i * 0.9) if (qn > 0 and e is None) else 0.0
            c.drawRRect(box, skia.Paint(AntiAlias=True, Color=C((14, 11, 28), 200 * ai)))
            c.drawRRect(box, skia.Paint(AntiAlias=True, Color=C(mix((120, 112, 168), GOLD, 0.6 * wait), (130 + 100 * wait) * ai),
                                        Style=skia.Paint.kStroke_Style, StrokeWidth=3))
            text(c, str(i + 1), 164, y, 60, SOFT, 6, 1.0, 0.55 * ai)
            text(c, "?", 262, y, 58, mix(SOFT, GOLD, wait), 6, 1 + 0.12 * wait, (0.45 + 0.5 * wait) * ai)
        if e is not None and q > 0:
            q = min(q, 1.0)
            drop = 1 - q * q                     # chute qui accélère ; la ligne reste toujours entière à l'écran
            hit = math.exp(-6 * (tk - T_SLAM)) if (i == mine and tk >= T_SLAM) else 0.0
            al = min(1.0, q * 6) * ai
            cols = STYLES[e["ball"]]["cols"]
            c.save()
            c.translate(CX, y - 20 * drop)
            c.scale(1 + 0.16 * drop, 1 + 0.16 * drop)
            c.translate(-CX, -y)
            if al < 0.995:
                c.saveLayer(skia.Rect.MakeLTRB(100, y - 64, 880, y + 64), skia.Paint(Color=skia.Color(255, 255, 255, int(255 * al))))
            c.drawRRect(box, skia.Paint(AntiAlias=True, Color=C(mix(mix((14, 11, 28), cols[2], 0.22), WHITE, 0.8 * hit))))
            c.drawRRect(box, skia.Paint(AntiAlias=True, Color=C(mix(GOLD if i == 0 else SOFT, WHITE, hit)),
                                        Style=skia.Paint.kStroke_Style, StrokeWidth=5 if i == 0 else 3))
            text(c, str(i + 1), 164, y, 64, GOLD if i == 0 else WHITE, 6, 1 + 0.5 * hit)
            if e["ball"] in HERO_DRAW:           # la vraie bille, dès le début de la chute
                HERO_DRAW[e["ball"]](c, 262, y, 38, t + tk)
            else:
                pastille(c, 262, y, 38, cols)
            text(c, e["ball"], 322, y, 58, WHITE, 6, align=-1)
            text(c, f"WAVE {e['wave']}", 846, y - 17, 48, GOLD, 6, align=1)
            text(c, f"{e['kills']} KILLS", 846, y + 30, 30, SOFT, 4, align=1)
            if al < 0.995:
                c.restore()
            c.restore()
    if qn > 0:
        text(c, "Who's next?", CX, NEXT_Y, 96, GOLD, 9, 1 + 0.5 * math.exp(-9 * qn) + 0.03 * math.sin(qn * 6), min(1.0, qn / 0.08))
        done = {e["ball"] for e in sh.board["entries"]}
        for j, name in enumerate(b for b in ws.BALLS if b not in done):      # celles qui n'ont pas encore joué
            qj = qn - 0.02 - 0.02 * j
            if qj <= 0:
                continue
            x, y, al = GRID_X[j % 3], GRID_Y + GRID_DY * (j // 3), min(1.0, qj / 0.08)
            pastille(c, x, y, 38 * (1 + 0.35 * math.exp(-10 * qj)), STYLES[name]["cols"], al)
            size = min(40.0, 40.0 * 268 / font(40).measureText(name))
            text(c, name, x, y + 66, size, WHITE, 6, 1.0, al)


def frame(f):
    """dessine l'image f (0 = première image) et renvoie le tableau BGRA (H, W, 4)"""
    sh = G["sh"]
    f = min(max(int(f), 0), sh.nf - 1)
    s = sh.snaps[f]
    t, tv = float(sh.T[f]), f / FPS
    tk = (f - sh.over) / FPS                     # temps depuis la défaite (négatif avant)
    whole = f < sh.thaw                          # la bille reste entière jusqu'à la fin de la pause
    wave, ratio = s["wave"], s["hp"] / sh.hp0
    hx, hy, hr = AX + s["x"] * SC, AY + s["y"] * SC, s["r"] * SC
    lean = (float(sh.lean[f, 0]), float(sh.lean[f, 1]))
    heat = min(1.0, (wave - 1) / 8)              # la tension monte avec les vagues
    danger = float(np.clip((0.35 - ratio) / 0.35, 0, 1)) if tk < 0 else 0.0
    fire = 1.0 if tk <= 0 else float(1 - smooth(tk, (sh.thaw - sh.over) / FPS, 1.7))
    boss = bool(len(s["foes"])) and bool((s["foes"][:, 1] == 4).any())
    aw, ah = float(sh.since_wave[f]), float(sh.since_hurt[f])
    hurt = math.exp(-9 * ah)
    cracks = 0 if ratio > 0.6 else min(7, 1 + int((0.6 - ratio) / 0.6 * 7))
    white = 0.85 * math.exp(-5 * tk) if 0 <= tk and whole else 0.0
    hero = HERO_DRAW[sh.ball]

    scene, c = G["scene"], G["s_scene"].getCanvas()
    scene[:] = G["bg"]
    rr = skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(AX, AY, AX + AWP, AY + AHP), 16, 16)
    c.drawRRect(rr, skia.Paint(AntiAlias=True, Color=C(mix(FILL, (30, 5, 10), 0.55 * heat))))
    c.save()
    c.clipRRect(rr, skia.ClipOp.kIntersect, True)
    if wave >= 2 and tk < 0:
        draw_banner(c, sh, wave, aw)
    for t0, x, y, r, life in sh.discs:           # souffle d'une bombe : toute la zone touchée s'allume
        a = t - t0
        if 0 <= a < life:
            c.drawCircle(x, y, r, skia.Paint(AntiAlias=True, Color=C((255, 150, 200), 150 * (1 - a / life) ** 1.5), BlendMode=PLUS))
    for t0, x, y, col, r0, r1, life, wd in sh.rings:
        a = t - t0
        if 0 <= a < life:
            q = a / life
            c.drawCircle(x, y, r0 + (r1 - r0) * (1 - (1 - q) ** 2),
                         skia.Paint(AntiAlias=True, Color=C(np.asarray(col) * (1 - q) ** 1.3), BlendMode=PLUS,
                                    Style=skia.Paint.kStroke_Style, StrokeWidth=wd * (1 - q) + 1))
    draw_trail(c, s["fl"], t, fire)
    foes = s["foes"]
    for row in foes[np.argsort(-foes[:, 6], kind="stable")]:
        draw_foe(c, row, hx, hy, t)
    draw_particles(c, sh, f)
    if whole:
        glow_dot(c, hx, hy, hr * 3.4, (255, 120, 40), 105 + 40 * hurt, (255, 60, 10))
        hero(c, hx, hy, hr, t, lean, hurt, cracks, white)
    elif fire > 0.02:                            # la bille a éclaté : il reste une lueur qui s'éteint
        glow_dot(c, hx, hy, hr * 2.6, (255, 110, 30), 150 * fire, (255, 40, 0))
    if danger > 0:                               # peu de vie : le bord de l'arène pulse en rouge
        dp = skia.Paint(AntiAlias=True, Color=C(RED, 160 * danger * (0.45 + 0.55 * (0.5 + 0.5 * math.sin(tv * 14)))),
                        Style=skia.Paint.kStroke_Style, StrokeWidth=70)
        dp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 26))
        c.drawRRect(rr, dp)
    c.restore()
    fc = mix(FRAME_COL, wave_col(wave), 0.25 + 0.5 * heat)
    if boss:
        fc = mix(fc, FOES["boss"]["col"], 0.6 + 0.3 * math.sin(tv * 9))
    fc = mix(fc, RED, danger * (0.5 + 0.5 * math.sin(tv * 14)))
    fc = mix(fc, WHITE, math.exp(-5 * aw) if wave > 1 else 0.0)
    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(AX - 3, AY - 3, AX + AWP + 3, AY + AHP + 3), 18, 18),
                skia.Paint(AntiAlias=True, Color=C(fc), Style=skia.Paint.kStroke_Style, StrokeWidth=6 + 3 * heat))

    # halo lumineux : image réduite, seuillée, floutée, puis ajoutée (avec l'ambiance et l'éclair)
    small = scene[:, :, :3].reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3), dtype=np.float32)
    small = np.maximum(small - 34, 0) * 1.15
    glow = np.fft.irfft2(np.fft.rfft2(small, axes=(0, 1)) * G["blur"], s=(H // 4, W // 4), axes=(0, 1))
    amb = mix((255, 120, 40), (255, 40, 30), heat)[::-1]
    glow += G["amb"] * amb[None, None, :] * ((0.035 + 0.04 * heat) * fire)
    fl = float(sh.flash[f])
    if fl > 0.004:
        glow += G["flash_q"] * (255 * fl)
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
    ox, oy = (int(round(v * sh.shake[f])) for v in sh.noise[f])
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
    if whole:                                    # la bille, redessinée par-dessus le halo : le verre reste net
        hero(c, hx + ox, hy + oy, hr, t, lean, hurt, cracks, white)
    for f0, label, x, y in sh.popups:
        a = (f - f0) / FPS
        if 0 <= a < 1.1:
            text(c, label, float(np.clip(x, AX + 130, AX + AWP - 130)), float(np.clip(y - 90 - 80 * a, AY + 40, AY + AHP - 40)),
                 64, GREEN, 7, 1 + 0.4 * math.exp(-9 * a), min(1.0, (1.1 - a) / 0.25))
    if tk > 0:
        draw_board(c, sh, tk, t)
    draw_hud(c, sh, f, s, tk)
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
    ap.add_argument("--out", default="wave_survival_ep1.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    ap.add_argument("--jobs", type=int, default=0, help="processus de rendu (0 = automatique, 1 = un seul)")
    ap.add_argument("--frames", default=None,
                    help="exporte des images PNG sans ffmpeg : secondes séparées par des virgules, ou boss (arrivée du boss), "
                         "ko (défaite), board (classement), last (dernière image)")
    ap.add_argument("--frames-dir", default="frames_v2", help="dossier des images de --frames")
    ap.add_argument("--wav", default=None, help="exporte le son seul en WAV, sans ffmpeg")
    a = ap.parse_args()
    init()
    sh = G["sh"]
    print(sh.describe(), flush=True)
    if not sh.check():                           # on ne dessine que la partie officielle
        sys.exit(f"La partie rejouée ne correspond pas à leaderboard.json.\n  attendu : {sh.official}\n  obtenu  : {sh.result}")
    print("Partie officielle retrouvée : " + ", ".join(f"{k} {v}" for k, v in sh.result.items()), flush=True)
    if a.wav:
        os.makedirs(os.path.dirname(os.path.abspath(a.wav)), exist_ok=True)
        st, info = build_audio(sh)
        write_wav(a.wav, st)
        print(f"Son écrit : {a.wav} ({len(st) / SR:.3f} s)")
        print(f"  crête {20 * math.log10(info['peak']):.2f} dB, {info['clipped']} échantillon saturé, limiteur "
              f"{info['limit_db']:.1f} dB au plus, actif {100 * info['limit_active']:.2f} % du temps")
        print(f"  niveau moyen {info['rms']:.1f} dB, première seconde {info['first_second']:.1f} dB, pause de la défaite "
              f"{info['pause']:.1f} dB, « Who's next? » {info['end']:.1f} dB, dernière demi-seconde {info['last']:.1f} dB")
        print("  niveau par vague (dB) : " + "  ".join(f"{j + 1}: {v:.1f}" for j, v in enumerate(info["waves"])))
    if a.frames:
        os.makedirs(a.frames_dir, exist_ok=True)
        special = {"last": sh.nf - 1, "ko": sh.over + 4, "board": sh.over + int(3.3 * FPS),
                   "boss": (sh.boss_spawn[0] + 20) if sh.boss_spawn else 0}
        for tok in a.frames.split(","):
            tok = tok.strip()
            f = special[tok] if tok in special else int(round(float(tok) * FPS))
            f = min(max(f, 0), sh.nf - 1)
            path = os.path.join(a.frames_dir, f"ws2_{f:05d}_{f / FPS:06.3f}s.png")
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
            with Pool(jobs, initializer=init) as pool:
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
    print(f"Vidéo écrite : {a.out} ({sh.D:.2f} s, {sh.ball}, graine {sh.entry['seed']})")


if __name__ == "__main__":
    main()
