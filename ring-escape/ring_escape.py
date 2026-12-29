#!/usr/bin/env python3
"""
Ring Escape : génère une vidéo TikTok verticale (1080x1920) "satisfaisante".

Une balle rebondit à l'intérieur d'anneaux concentriques qui tournent.
Chaque anneau a une ouverture : quand la balle passe par l'ouverture,
l'anneau explose et les anneaux suivants se resserrent. Chaque rebond joue
la note suivante d'une mélodie du domaine public (Für Elise, Beethoven,
synthétisée ici, donc aucun droit d'enregistrement).

Dépendances : pip install pygame-ce numpy   +  ffmpeg dans le PATH

Exemples :
    python ring_escape.py                         # cherche une bonne graine puis rend la vidéo
    python ring_escape.py --rings 25 --min 55 --max 70
    python ring_escape.py --seed 42 --out ma_video.mp4
    python ring_escape.py --title "Can it escape|all 20 rings?"
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import wave

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import pygame.gfxdraw

# ---------------------------------------------------------------- réglages
W, H = 1080, 1920
CX, CY = W // 2, 1010          # centre des anneaux
FPS = 60
SUBSTEPS = 8

R0 = 180.0                     # rayon de l'anneau intérieur
SPACING = 22.0                 # écart entre deux anneaux
THICK = 6.0                    # épaisseur d'un anneau
BALL_R = 13.0
GAP = math.radians(50)         # taille de l'ouverture
GRAVITY = 2200.0
VMIN, VMAX = 950.0, 1450.0
END_HOLD = 3.0                 # secondes après la sortie de la balle

BG_TOP = (10, 8, 24)
BG_BOT = (2, 2, 8)

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

# Für Elise (Beethoven, 1810) : domaine public
_N = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3,
      "G": -2, "G#": -1, "A": 0, "A#": 1, "B": 2}


def note_freq(name):
    pitch, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((_N[pitch] + 12 * (octave - 4)) / 12)


MELODY = ("E5 D#5 E5 D#5 E5 B4 D5 C5 A4 C4 E4 A4 B4 E4 G#4 B4 C5 E4 "
          "E5 D#5 E5 D#5 E5 B4 D5 C5 A4 C4 E4 A4 B4 E4 C5 B4 A4 "
          "B4 C5 D5 E5 G4 F5 E5 D5 F4 E5 D5 C5 E4 D5 C5 B4 E4").split()


def hsv(h, s, v):
    c = pygame.Color(0)
    c.hsva = ((h % 1.0) * 360, s * 100, v * 100, 100)
    return (c.r, c.g, c.b)


def ring_hue(i):
    return 0.55 + i * 0.045


# ---------------------------------------------------------------- physique
class Ring:
    def __init__(self, i):
        self.i = i
        self.angle = i * 0.42                                  # ouvertures en spirale
        self.speed = (0.9 + 0.55 * math.sin(i * 1.7 + 0.5) ** 2) * (1 if i % 2 == 0 else -1)
        self.r = R0 + i * SPACING
        self.alive = True
        self.pulse = 0.0


class Sim:
    """Simulation déterministe : même graine = même vidéo."""

    def __init__(self, seed, n_rings):
        self.rng = random.Random(seed)
        self.n = n_rings
        self.rings = [Ring(i) for i in range(n_rings)]
        self.k = 0                                             # anneau intérieur actif
        a = self.rng.uniform(0, 2 * math.pi)
        self.p = [math.cos(a) * 40, -60.0]
        sp = self.rng.uniform(300, 600)
        a = self.rng.uniform(0, 2 * math.pi)
        self.v = [math.cos(a) * sp, math.sin(a) * sp]
        self.passing = False
        self.t = 0.0
        self.events = []        # (t, "bounce"|"break"|"escape", data)
        self.escaped_at = None

    def inner(self):
        return self.rings[self.k] if self.k < self.n else None

    def step(self, dt):
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            self._sub(h)

    def _sub(self, h):
        self.t += h
        old_in = self.inner()
        old_r = old_in.r if old_in else None
        smooth = 1 - math.exp(-h * 10)
        for rg in self.rings:
            if not rg.alive:
                continue
            rg.angle += rg.speed * h
            target = R0 + (rg.i - self.k) * SPACING
            rg.r += (target - rg.r) * smooth
            rg.pulse *= math.exp(-h * 8)
        # la balle suit le resserrement de l'anneau intérieur
        inn = self.inner()
        if inn and old_in is inn and old_r:
            f = inn.r / old_r
            self.p[0] *= f
            self.p[1] *= f

        self.v[1] += GRAVITY * h
        self.p[0] += self.v[0] * h
        self.p[1] += self.v[1] * h

        if not inn:
            return
        d = math.hypot(*self.p)
        inner_edge = inn.r - THICK / 2
        if d + BALL_R >= inner_edge or self.passing:
            ang = math.atan2(self.p[1], self.p[0])
            rel = (ang - inn.angle + math.pi) % (2 * math.pi) - math.pi
            half_ball = math.asin(min(1.0, BALL_R / max(d, BALL_R)))
            in_gap = abs(rel) < GAP / 2 - half_ball
            if not self.passing and in_gap:
                self.passing = True
            if self.passing:
                if d > inn.r + THICK / 2 + 2:
                    inn.alive = False
                    self.events.append((self.t, "break", inn.i))
                    self.k += 1
                    self.passing = False
                    if self.k >= self.n:
                        self.escaped_at = self.t
                        self.events.append((self.t, "escape", None))
                elif d + BALL_R < inner_edge:
                    self.passing = False
                return
            nx, ny = self.p[0] / d, self.p[1] / d
            vn = self.v[0] * nx + self.v[1] * ny
            if vn > 0:
                self.v[0] -= 2 * vn * nx
                self.v[1] -= 2 * vn * ny
                rot = self.rng.uniform(-0.13, 0.13)
                c, s = math.cos(rot), math.sin(rot)
                self.v = [self.v[0] * c - self.v[1] * s, self.v[0] * s + self.v[1] * c]
                # garder une vitesse vivante, toujours vers l'intérieur
                if self.v[0] * nx + self.v[1] * ny > -200:
                    self.v[0] -= nx * 300
                    self.v[1] -= ny * 300
                sp = math.hypot(*self.v)
                tgt = min(max(sp, VMIN), VMAX)
                self.v = [self.v[0] * tgt / sp, self.v[1] * tgt / sp]
                inn.pulse = 1.0
                self.events.append((self.t, "bounce", (math.atan2(ny, nx), inn.i, vn)))
            pen = d + BALL_R - inner_edge
            self.p[0] -= nx * pen
            self.p[1] -= ny * pen


def simulate(seed, n_rings, max_time):
    sim = Sim(seed, n_rings)
    dt = 1 / FPS
    while sim.escaped_at is None and sim.t < max_time:
        sim.step(dt)
    return sim


def find_seed(n_rings, tmin, tmax, start, tries=400):
    """Cherche une graine dont la durée tombe dans [tmin, tmax] avec un bon rythme."""
    best = None
    for seed in range(start, start + tries):
        sim = simulate(seed, n_rings, tmax + 1)
        if sim.escaped_at is None:
            continue
        breaks = [t for t, kind, _ in sim.events if kind == "break"]
        gaps = np.diff([0.0] + breaks)
        dur = sim.escaped_at + END_HOLD
        ok = tmin <= dur <= tmax and breaks[0] < 2.5 and gaps.max() < 6.5
        # finale : les derniers anneaux tombent vite (montée de tension)
        if ok:
            score = gaps.max() + gaps[-5:].mean()
            if best is None or score < best[0]:
                best = (score, seed, dur)
    if best is None:
        sys.exit("Aucune graine trouvée : élargis --min/--max ou change --rings.")
    return best[1], best[2]


# ---------------------------------------------------------------- audio
SR = 44100


def piano(freq, dur=1.8, vel=1.0):
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for hmul, amp in ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.12), (5, 0.06)):
        out += amp * np.sin(2 * np.pi * freq * hmul * t * (1 + 0.0004 * hmul)) * np.exp(-t * (2.2 + 1.1 * hmul))
    attack = np.minimum(1, t / 0.004)
    return out * attack * vel * 0.32


def bell(freq, dur=2.2, vel=1.0):
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for ratio, amp, dec in ((1, 1, 2.0), (2.76, 0.5, 3.5), (5.4, 0.25, 6), (8.9, 0.12, 9)):
        out += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-t * dec)
    return out * np.minimum(1, t / 0.002) * vel * 0.18


def whoosh(dur=0.5, rng=None):
    rng = rng or np.random.default_rng(0)
    n = int(SR * dur)
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, np.ones(30) / 30, mode="same")      # filtre passe-bas simple
    t = np.arange(n) / SR
    return noise * np.exp(-t * 9) * 0.5


def add(buf, sig, t):
    i = int(t * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]


def build_audio(events, total, path):
    buf = np.zeros(int(SR * (total + 2)))
    note_i = 0
    last_note = "A4"
    nrng = np.random.default_rng(1)
    for t, kind, data in events:
        if kind == "bounce":
            name = MELODY[note_i % len(MELODY)]
            note_i += 1
            last_note = name
            add(buf, piano(note_freq(name), vel=0.85 + 0.15 * min(1, abs(data[2]) / VMAX)), t)
        elif kind == "break":
            f = note_freq(last_note)
            add(buf, bell(f * 2, vel=0.9), t)
            add(buf, piano(f / 4, dur=2.5, vel=0.7), t)
            add(buf, whoosh(rng=nrng) * 0.25, t)
        elif kind == "escape":
            for j, n in enumerate(["A3", "C4", "E4", "A4", "C5", "E5", "A5"]):
                add(buf, piano(note_freq(n), dur=3.0, vel=1.0), t + j * 0.07)
                add(buf, bell(note_freq(n) * 2, dur=3.0, vel=0.35), t + j * 0.07)
            add(buf, piano(note_freq("A2"), dur=3.5, vel=1.0), t)
    # petite réverbération par convolution FFT
    ir_len = int(SR * 1.4)
    tt = np.arange(ir_len) / SR
    ir = np.random.default_rng(7).standard_normal(ir_len) * np.exp(-tt * 4.5) * 0.035
    ir[0] = 1.0
    nfft = 1 << (len(buf) + ir_len).bit_length()
    wet = np.fft.irfft(np.fft.rfft(buf, nfft) * np.fft.rfft(ir, nfft), nfft)[: len(buf)]
    wet = np.tanh(wet / np.max(np.abs(wet)) * 1.2) * 0.89
    fade = int(SR * 0.6)
    wet = wet[: int(SR * total)]
    wet[-fade:] *= np.linspace(1, 0, fade)
    stereo = np.stack([wet, np.roll(wet, 240) * 0.97], axis=1)
    data = (stereo * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


# ---------------------------------------------------------------- rendu
def load_font(size):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return pygame.font.Font(f, size)
    return pygame.font.Font(None, int(size * 1.3))


def text_surface(font, txt, color=(255, 255, 255), outline=6):
    base = font.render(txt, True, color)
    w, h = base.get_width() + outline * 2, base.get_height() + outline * 2
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    shadow = font.render(txt, True, (0, 0, 0))
    for dx in range(-outline, outline + 1, 2):
        for dy in range(-outline, outline + 1, 2):
            if dx * dx + dy * dy <= outline * outline:
                surf.blit(shadow, (dx + outline, dy + outline))
    surf.blit(base, (outline, outline))
    return surf


def arc_polygon(cx, cy, r, thick, start, span, n):
    pts_out, pts_in = [], []
    ro, ri = r + thick / 2, r - thick / 2
    for j in range(n + 1):
        a = start + span * j / n
        c, s = math.cos(a), math.sin(a)
        pts_out.append((cx + c * ro, cy + s * ro))
        pts_in.append((cx + c * ri, cy + s * ri))
    return pts_out + pts_in[::-1]


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max", "col", "size")

    def __init__(self, x, y, vx, vy, life, col, size):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.max = life
        self.col, self.size = col, size


def render(seed, n_rings, title, out, preview=False):
    sim_check = simulate(seed, n_rings, 600)
    if sim_check.escaped_at is None:
        sys.exit("Cette graine ne termine pas.")
    total = sim_check.escaped_at + END_HOLD
    n_frames = int(total * FPS)
    print(f"Graine {seed} : durée {total:.1f} s, {n_frames} images")

    tmp = tempfile.mkdtemp()
    wav = os.path.join(tmp, "audio.wav")
    build_audio(sim_check.events, total, wav)

    pygame.font.init()
    screen = pygame.Surface((W, H))
    bg = pygame.Surface((W, H))
    for y in range(H):
        k = y / H
        bg.fill(tuple(int(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOT)), (0, y, W, 1))
    GS = 4
    glow = pygame.Surface((W // GS, H // GS))

    f_title = load_font(84)
    f_count = load_font(64)
    f_small = load_font(40)
    f_big = load_font(150)
    lines = title.split("|")
    title_surfs = [text_surface(f_title, ln) for ln in lines]

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav,
           "-c:v", "libx264", "-preset", "veryfast" if preview else "medium",
           "-crf", "23" if preview else "17", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    sim = Sim(seed, n_rings)
    prng = random.Random(seed + 999)
    particles = []
    shocks = []           # (rayon, vie, couleur)
    trail = []
    ev_seen = 0
    bounces = 0
    shake = 0.0
    flash = 0.0
    escape_t = None

    for frame in range(n_frames):
        sim.step(1 / FPS)
        t = sim.t
        # --- événements de cette image
        for ev in sim.events[ev_seen:]:
            et, kind, data = ev
            if kind == "bounce":
                bounces += 1
                a, ri, vn = data
                rg = sim.rings[ri]
                col = hsv(ring_hue(ri), 0.7, 1)
                px, py = CX + math.cos(a) * (rg.r - THICK / 2), CY + math.sin(a) * (rg.r - THICK / 2)
                for _ in range(7):
                    aa = a + math.pi + prng.uniform(-1.1, 1.1)
                    sp = prng.uniform(150, 450)
                    particles.append(Particle(px, py, math.cos(aa) * sp, math.sin(aa) * sp,
                                              prng.uniform(0.25, 0.5), col, prng.uniform(2, 4)))
            elif kind == "break":
                rg = sim.rings[data]
                col = hsv(ring_hue(data), 0.75, 1)
                for _ in range(70):
                    a = prng.uniform(0, 2 * math.pi)
                    rel = (a - rg.angle + math.pi) % (2 * math.pi) - math.pi
                    if abs(rel) < GAP / 2:
                        continue
                    sp = prng.uniform(120, 650)
                    particles.append(Particle(CX + math.cos(a) * rg.r, CY + math.sin(a) * rg.r,
                                              math.cos(a) * sp, math.sin(a) * sp - 120,
                                              prng.uniform(0.7, 1.4), col, prng.uniform(3, 7)))
                shocks.append([rg.r, 1.0, col])
                shake = 9.0
                flash = 0.25
            elif kind == "escape":
                escape_t = et
                for _ in range(260):
                    a = prng.uniform(0, 2 * math.pi)
                    sp = prng.uniform(200, 1300)
                    particles.append(Particle(CX, CY, math.cos(a) * sp, math.sin(a) * sp - 300,
                                              prng.uniform(1.2, 2.6), hsv(prng.random(), 0.7, 1),
                                              prng.uniform(4, 9)))
                shake = 20.0
                flash = 0.6
        ev_seen = len(sim.events)

        dt = 1 / FPS
        shake *= math.exp(-dt * 9)
        flash *= math.exp(-dt * 6)
        ox = prng.uniform(-shake, shake)
        oy = prng.uniform(-shake, shake)
        cx, cy = CX + ox, CY + oy

        screen.blit(bg, (0, 0))
        glow.fill((0, 0, 0))

        # --- anneaux
        for rg in sim.rings:
            if not rg.alive or rg.r - THICK > 1150:
                continue
            active = rg.i == sim.k
            v = 1.0 if active else 0.62
            col = hsv(ring_hue(rg.i) + t * 0.01, 0.72, v)
            th = THICK + rg.pulse * 5 + (2 if active else 0)
            start = rg.angle + GAP / 2
            span = 2 * math.pi - GAP
            npts = max(24, int(rg.r * 0.35))
            poly = arc_polygon(cx, cy, rg.r, th, start, span, npts)
            pygame.draw.polygon(screen, col, poly)
            pygame.gfxdraw.aapolygon(screen, poly, col)
            gpoly = [(x / GS, y / GS) for x, y in arc_polygon(cx, cy, rg.r, th + 10, start, span, npts // 2)]
            gcol = tuple(int(c * (0.9 if active else 0.45)) for c in col)
            pygame.draw.polygon(glow, gcol, gpoly)

        # --- ondes de choc
        for s in shocks:
            s[0] += 900 * dt
            s[1] -= dt * 1.6
        shocks = [s for s in shocks if s[1] > 0]
        for r, life, col in shocks:
            c = tuple(int(ch * life) for ch in col)
            pygame.draw.circle(screen, c, (int(cx), int(cy)), int(r), max(1, int(5 * life)))
            pygame.draw.circle(glow, c, (int(cx / GS), int(cy / GS)), int(r / GS), 2)

        # --- particules
        alive_p = []
        for p in particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += 1400 * dt
            p.vx *= 0.985
            p.x += p.vx * dt
            p.y += p.vy * dt
            k = p.life / p.max
            c = tuple(int(ch * k) for ch in p.col)
            pygame.draw.circle(screen, c, (int(p.x + ox), int(p.y + oy)), max(1, int(p.size * (0.4 + 0.6 * k))))
            alive_p.append(p)
        particles = alive_p[-1500:]

        # --- balle et traînée
        bx, by = cx + sim.p[0], cy + sim.p[1]
        trail.append((bx, by))
        trail = trail[-16:]
        ball_col = hsv(ring_hue(min(sim.k, n_rings - 1)) + t * 0.01, 0.55, 1)
        for j, (tx, ty) in enumerate(trail[:-1]):
            k = (j + 1) / len(trail)
            c = tuple(int(ch * k * 0.8) for ch in ball_col)
            pygame.draw.circle(screen, c, (int(tx), int(ty)), max(1, int(BALL_R * k)))
        if -50 < by < H + 50:
            pygame.gfxdraw.filled_circle(screen, int(bx), int(by), int(BALL_R) + 3, ball_col)
            pygame.gfxdraw.aacircle(screen, int(bx), int(by), int(BALL_R) + 3, ball_col)
            pygame.gfxdraw.filled_circle(screen, int(bx), int(by), int(BALL_R) - 1, (255, 255, 255))
            pygame.gfxdraw.aacircle(screen, int(bx), int(by), int(BALL_R) - 1, (255, 255, 255))
            pygame.draw.circle(glow, ball_col, (int(bx / GS), int(by / GS)), int(BALL_R * 2.2 / GS) + 2)

        # --- halo lumineux
        g = pygame.transform.gaussian_blur(glow, 5)
        g = pygame.transform.smoothscale(g, (W, H))
        screen.blit(g, (0, 0), special_flags=pygame.BLEND_ADD)
        if flash > 0.01:
            screen.fill((int(70 * flash),) * 3, special_flags=pygame.BLEND_ADD)

        # --- textes
        y = 210
        for s in title_surfs:
            screen.blit(s, (W // 2 - s.get_width() // 2, y))
            y += s.get_height() - 8
        left = n_rings - sim.k
        if escape_t is None:
            cs = text_surface(f_count, f"RINGS LEFT: {left}", hsv(ring_hue(sim.k), 0.45, 1), 5)
        else:
            cs = text_surface(f_count, f"ALL {n_rings} RINGS BROKEN", (255, 230, 120), 5)
        screen.blit(cs, (W // 2 - cs.get_width() // 2, 1600))
        bs = text_surface(f_small, f"bounces: {bounces}", (200, 200, 220), 4)
        screen.blit(bs, (W // 2 - bs.get_width() // 2, 1690))

        if escape_t is not None:
            age = t - escape_t
            sc = min(1.0, age / 0.25)
            sc = 1 + 0.25 * math.sin(sc * math.pi) if sc < 1 else 1.0
            es = text_surface(f_big, "ESCAPED!", (255, 255, 255), 8)
            es = pygame.transform.smoothscale_by(es, sc * min(1, age * 6 + 0.2))
            screen.blit(es, (W // 2 - es.get_width() // 2, CY - es.get_height() // 2))

        ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
        if frame % 300 == 0:
            print(f"  image {frame}/{n_frames}", flush=True)

    ff.stdin.close()
    ff.wait()
    print("Vidéo écrite :", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rings", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None, help="graine fixe (sinon recherche automatique)")
    ap.add_argument("--start", type=int, default=0, help="première graine testée par la recherche")
    ap.add_argument("--min", type=float, default=56, help="durée minimale (s)")
    ap.add_argument("--max", type=float, default=68, help="durée maximale (s)")
    ap.add_argument("--title", default=None, help="titre, '|' pour un retour à la ligne")
    ap.add_argument("--out", default="ring_escape.mp4")
    ap.add_argument("--preview", action="store_true", help="encodage rapide, qualité moindre")
    a = ap.parse_args()
    if a.seed is None:
        a.seed, dur = find_seed(a.rings, a.min, a.max, a.start)
        print(f"Graine choisie : {a.seed} ({dur:.1f} s)")
    title = a.title or f"Can the ball escape|all {a.rings} rings?"
    render(a.seed, a.rings, title, a.out, a.preview)


if __name__ == "__main__":
    main()
