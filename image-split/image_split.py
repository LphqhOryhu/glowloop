#!/usr/bin/env python3
"""
Image Split : « Devine l'image ».
Transforme n'importe quelle image en vidéo TikTok verticale (1080x1920, 60 images/s) qui reboucle, image et son.

Un carré d'une seule couleur se coupe en 2, puis chaque morceau encore en 2 : 1, 2, 4, 8... jusqu'à 16 384.
Chaque morceau prend la couleur moyenne de sa zone : l'image devient nette peu à peu.
À la fin, l'image nette et la réponse restent 1,5 s, puis les morceaux se referment en un seul carré.

Dépendances : pip install -r requirements.txt   (skia-python, numpy, pillow)
              ffmpeg dans le PATH, seulement pour écrire le mp4
Police      : ../fonts/inter/Inter-ExtraBold.otf (fournie dans le dépôt)
Emojis      : emoji/*.png (Noto Emoji, fournis dans le dépôt) : même rendu sous Windows et Linux

Exemples :
    python image_split.py --image photo.jpg --answer "UN TIGRE"                 # vidéo finale : photo_split.mp4
    python image_split.py --image photo.jpg --preview                           # planche PNG : trop facile, trop dur ?
    python image_split.py --image photo.jpg --answer "UN TIGRE" --focus 0.5,0.4 --zoom 1.5
    python image_split.py --image photo.jpg --answer "UN TIGRE" --frames 0,0.5,c8,answer,close,last
    python image_split.py --image photo.jpg --answer "UN TIGRE" --wav son.wav

--focus x,y : le point à garder au centre du carré, en fractions de l'image (0.5,0.5 = centre) ou en pixels.
--zoom      : 1 = le plus grand carré possible, 2 = un carré deux fois plus serré.
--seed      : sens de la première découpe, sens de la lame à chaque découpe, tonalité des notes.
"""
import argparse
import itertools
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
import skia

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- réglages
W, H, FPS, SR = 1080, 1920, 60, 44100
# zones couvertes par l'interface de TikTok : aucun texte dedans
SAFE_TOP, SAFE_BOTTOM, SAFE_RIGHT = 150, 400, 140
SQ = 920                          # côté du carré
CX, CY = 540, 970                 # son centre : il tient entre x = 80 et 1000, y = 510 et 1430
NCUT = 14                         # 14 découpes : 2 puissance 14 = 16 384 morceaux (128 x 128)
TEX = 1024                        # taille de travail de l'image : 8 px par morceau final
MIN_SIDE, SOFT_SIDE = 256, 700    # carré recadré : refusé en dessous de 256 px, prévenu en dessous de 700 px

BG = (9, 9, 12)                   # fond presque noir, uni
WHITE = (255, 255, 255)
SOFT = (160, 160, 174)
ANSWER_COL = (255, 212, 84)
LINE_COL = (250, 250, 252)

QUESTION = "Qu’est-ce que c’est\u00a0?\u00a0\U0001F440"
CTA = "Ta réponse en commentaire\u00a0\U0001F447"
EMOJI = {"\U0001F440": "1f440.png", "\U0001F447": "1f447.png"}

TEXT_W = 800                      # largeur maximale des textes, centrés sur le carré : de x = 140 à x = 940
TOP_Y0, TOP_Y1 = 158, 368         # zone de la question, puis de la réponse
LINE_H = 1.14                     # interligne, en tailles de police
COUNT_Y, COUNT_SIZE, LABEL_SIZE = 434, 78, 40
CTA_Y, CTA_SIZE = 1489, 50

# --- le temps (secondes)
LEAD = 0.06                       # la première découpe commence 0,06 s avant l'image 0 : elle est déjà en cours
FAST = dict(sweep=0.12, open=0.14, hold=0.06, close=0.26)    # découpes 1 à 6 : lame, écartement, pause, retour
SLOW = dict(sweep=0.26, open=0.20, hold=0.16, close=0.34)    # découpes 7 à 14, plus posées
FAST_T = (-LEAD, 0.55, 1.20, 1.90, 2.65, 3.45)               # débuts des 6 premières découpes (64 morceaux à 4 s)
END_GAP = 2.0                     # écart entre les découpes 12, 13 et 14
TAIL = 5.0                        # de la dernière découpe au retour à la première image
ANSWER_T = 1.5                    # durée de l'image nette et de la réponse
CLOSE_T = 0.84                    # durée de la fermeture en un seul carré
REVEAL_FADE = 0.25                # les 16 384 morceaux deviennent l'image nette
CTA_LEVEL = 8                     # « Ta réponse en commentaire » arrive à 256 morceaux
D_MIN, D_MAX, D_DEFAULT = 24.0, 40.0, 30.0

GAP_REL, GAP_MAX = 0.044, 30.0    # écartement : 4,4 % du morceau, 30 px au plus
BLADE_FADE = 0.07                 # la ligne blanche s'éteint une fois le morceau coupé

FONT_CANDIDATES = [
    os.path.join(HERE, "..", "fonts", "inter", "Inter-ExtraBold.otf"),
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

# --- le son
SCALE = (0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26, 28, 31)   # gamme pentatonique majeure : une note par découpe
ROOTS = (220.00, 246.94, 261.63, 293.66)                      # la, si, do, ré : la graine choisit
CEIL = 10 ** (-2 / 20)                                        # crête à -2 dB : aucune saturation


def die(msg):
    sys.exit("Erreur : " + msg)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def count_text(n):
    return f"{n:,}".replace(",", " ")


# ---------------------------------------------------------------- l'image
def parse_focus(s):
    try:
        x, y = (float(v) for v in s.replace(";", ",").split(","))
    except ValueError:
        die(f"--focus attend deux nombres séparés par une virgule, par exemple 0.5,0.4 (reçu : {s})")
    return x, y


def load_image(path, focus, zoom):
    """renvoie (image de travail TEX x TEX, image nette SQ x SQ, compte rendu) : tableaux RVB flottants 0..255"""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        die("Pillow manque : pip install -r requirements.txt")
    Image.MAX_IMAGE_PIXELS = 400_000_000
    if not os.path.isfile(path):
        die(f"image introuvable : {path}")
    try:
        im = Image.open(path)
        im.load()
    except UnidentifiedImageError:
        die(f"image illisible : {path} n'est pas un fichier JPG, PNG ou WEBP valide.")
    except Image.DecompressionBombError:
        die(f"image trop grande : {path} dépasse 400 millions de pixels. La réduire avant.")
    except Exception as e:  # noqa: BLE001  (fichier tronqué, format inconnu de Pillow...)
        die(f"image illisible : {path} ({e.__class__.__name__} : {e})")
    notes = [f"{os.path.basename(path)} : {im.format}, {im.width}x{im.height}, mode {im.mode}"]
    try:
        turned = ImageOps.exif_transpose(im)      # photo de téléphone : l'orientation est dans l'EXIF
    except Exception:  # noqa: BLE001  (EXIF abîmé : on garde l'image telle quelle)
        turned = im
    if turned.size != im.size:
        notes.append(f"orientation EXIF corrigée : {turned.width}x{turned.height}")
    im = turned
    if im.mode in ("I", "F") or im.mode.startswith("I;16"):          # 16 bits ou flottant : ramené sur 8 bits
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        im = Image.fromarray(((a - lo) * (255 / max(hi - lo, 1e-9))).astype(np.uint8))
    im = im.convert("RGBA")
    w, h = im.size
    if zoom < 1:
        die("--zoom doit valoir au moins 1 (1 = le plus grand carré possible).")
    side = int(round(min(w, h) / zoom))
    if side < MIN_SIDE:
        die(f"image trop petite : après recadrage il reste un carré de {side} px, il en faut au moins {MIN_SIDE}. "
            "Prendre une image plus grande" + (" ou réduire --zoom." if zoom > 1 else "."))
    fx, fy = focus
    if max(fx, fy) <= 1:                           # fractions de l'image ; au-delà de 1, ce sont des pixels
        fx, fy = fx * w, fy * h
    x0 = int(round(min(max(fx - side / 2, 0), w - side)))
    y0 = int(round(min(max(fy - side / 2, 0), h - side)))
    im = im.crop((x0, y0, x0 + side, y0 + side))   # un carré : jamais de déformation
    notes.append(f"carré de {side} px pris en ({x0}, {y0})")
    if side < SOFT_SIDE:
        notes.append(f"attention : le carré ne fait que {side} px, l'image finale sera un peu floue")
    alpha = np.asarray(im.getchannel("A"), dtype=np.float32) / 255
    if alpha.min() < 0.996:                        # transparence : fond uni, clair ou sombre selon le sujet
        if alpha.max() < 0.02:
            die("image entièrement transparente dans la zone recadrée.")
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        lum = float(((rgb @ np.array([0.299, 0.587, 0.114], np.float32)) * alpha).sum() / alpha.sum()) / 255
        back = (240, 238, 232) if lum < 0.62 else (36, 38, 46)
        im = Image.alpha_composite(Image.new("RGBA", im.size, back + (255,)), im)
        notes.append(f"transparence : fond {'clair' if lum < 0.62 else 'sombre'} uni ajouté ({100 * (1 - alpha.mean()):.0f} % de vide)")
    im = im.convert("RGB")
    work = np.asarray(im.resize((TEX, TEX), Image.LANCZOS), dtype=np.float32)
    sharp = np.asarray(im.resize((SQ, SQ), Image.LANCZOS), dtype=np.float32)
    gain, sat, note = dullness(work)
    notes.append(note)
    return enhance(work, gain, sat), enhance(sharp, gain, sat), notes


def dullness(rgb):
    """mesure si l'image est terne : renvoie (gain de contraste, gain de saturation, compte rendu)"""
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    lo, hi = np.percentile(lum, [1, 99])
    spread = float(hi - lo)
    chroma = float((rgb.max(2) - rgb.min(2)).mean()) / 255
    gain = float(np.clip(0.80 / max(spread, 1e-3), 1.0, 1.2))         # histogramme étroit : contraste, x1,2 au plus
    sat = float(np.clip(0.19 / chroma, 1.0, 1.2)) if chroma > 0.03 else 1.0   # noir et blanc : on n'y touche pas
    if gain < 1.02 and sat < 1.02:
        return 1.0, 1.0, f"image assez vive (étendue {spread:.2f}, couleur {chroma:.2f}) : aucune retouche"
    return gain, sat, f"image terne (étendue {spread:.2f}, couleur {chroma:.2f}) : contraste x{gain:.2f}, saturation x{sat:.2f}"


def enhance(rgb, gain, sat):
    if gain == 1.0 and sat == 1.0:
        return rgb
    lum = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[:, :, None]
    mid = float(np.median(lum))
    out = lum + (rgb - lum) * sat
    return np.clip((out - mid) * gain + mid, 0, 255).astype(np.float32)


# ---------------------------------------------------------------- le déroulé
class Cut:
    pass


class Show:
    """tout le déroulé de la vidéo : les 14 découpes, la réponse, la fermeture. Le temps va de -LEAD à D - LEAD."""

    def __init__(self, work, duration, seed):
        rng = np.random.default_rng(seed)
        first_vertical = int(rng.integers(2))
        flips = rng.integers(2, size=NCUT)
        self.root = ROOTS[int(rng.integers(len(ROOTS)))]
        self.seed, self.D = seed, duration
        self.nf = int(round(duration * FPS))
        self.t_end = duration - LEAD
        last = duration - TAIL
        step = (last - 2 * END_GAP - FAST_T[-1]) / 6
        starts = list(FAST_T) + [FAST_T[-1] + step * (j + 1) for j in range(6)] + [last - END_GAP, last]
        rows = cols = 1
        self.lv = [work.reshape(1, TEX, 1, TEX, 3).mean((1, 3))]      # couleur moyenne de chaque morceau, par niveau
        self.cuts = []
        for j in range(NCUT):
            k = Cut()
            k.__dict__.update(FAST if j < 6 else SLOW)
            k.level, k.t0 = j + 1, starts[j]
            k.vertical, k.flip = (j + first_vertical) % 2 == 1, bool(flips[j])
            k.n, k.R = (cols, rows) if k.vertical else (rows, cols)   # n lignes de coupe, R rangées le long des lignes
            if k.vertical:
                cols *= 2
            else:
                rows *= 2
            self.lv.append(work.reshape(rows, TEX // rows, cols, TEX // cols, 3).mean((1, 3)))
            par, chi = self.lv[j], self.lv[j + 1]
            # repère de la découpe : u en travers des lignes, v le long des lignes, dans le sens de la lame
            if not k.vertical:
                par, chi = par.transpose(1, 0, 2), chi.transpose(1, 0, 2)
            if k.flip:
                par, chi = par[::-1], chi[::-1]
            k.rep, k.chi = np.repeat(par, 2, axis=1), np.ascontiguousarray(chi)
            sg = -1.0 if k.flip else 1.0
            k.matrix = (skia.Matrix.MakeAll(1, 0, CX, 0, sg, CY, 0, 0, 1) if k.vertical
                        else skia.Matrix.MakeAll(0, sg, CX, 1, 0, CY, 0, 0, 1))
            k.gap = min(GAP_MAX, GAP_REL * SQ / k.n)
            k.glide = k.open + k.hold + 0.5 * k.close                 # la couleur a fini de glisser au premier contact
            k.L = k.sweep + k.open + k.hold + k.close
            k.t_split = k.t0 + k.sweep                                # la lame a tout traversé : le compteur double
            k.t_knock = k.t0 + 0.5 * k.sweep + k.open + k.hold + 0.5 * k.close   # les morceaux se touchent
            self.cuts.append(k)
        for a, b in zip(self.cuts, self.cuts[1:]):
            if b.t0 < a.t0 + a.L:
                die(f"--duration {duration:g} est trop court : les découpes se chevauchent.")
        self.t_close = self.t_end - CLOSE_T
        self.t_rev = self.t_close - ANSWER_T
        self.t_cta = self.cuts[CTA_LEVEL - 1].t_split
        d = 1.105 ** np.arange(NCUT)                                  # fermeture : les derniers regroupements durent plus
        self.close_b = self.t_close + np.concatenate([[0.0], np.cumsum(d / d.sum())]) * CLOSE_T

    def wrap(self, t):
        return t - self.D if t >= self.t_end else t

    def cut_index(self, t):
        j = 0
        while j + 1 < NCUT and t >= self.cuts[j + 1].t0:
            j += 1
        return j

    def close_step(self, t):
        return int(min(NCUT - 1, max(0, np.searchsorted(self.close_b, t, side="right") - 1)))

    def level(self, t):
        """niveau affiché par le compteur : le nombre de morceaux vaut 2 puissance niveau"""
        if t >= self.t_close:
            return NCUT - 1 - self.close_step(t)
        return sum(1 for k in self.cuts if t >= k.t_split)

    def describe(self):
        out = [f"Durée {self.D:.2f} s ({self.nf} images), graine {self.seed}, première ligne "
               f"{'verticale' if self.cuts[0].vertical else 'horizontale'}, note de départ {self.root:.0f} Hz"]
        out.append("  découpes (début, en s) : " + "  ".join(f"{2 ** k.level}: {max(k.t0, 0):.2f}" for k in self.cuts))
        out.append(f"  « Ta réponse en commentaire » à {self.t_cta:.2f} s, réponse de {self.t_rev:.2f} à {self.t_close:.2f} s, "
                   f"fermeture jusqu'à {self.t_end:.2f} s")
        return "\n".join(out)


def gap_curve(tau, k):
    """écartement d'une rangée (0 à 1) : s'ouvre, tient, puis se referme avec un léger rebond"""
    x1 = np.clip(tau / k.open, 0, 1)
    x = (tau - k.open - k.hold) / k.close
    fall = 1 - (np.clip(x, 0, 0.5) / 0.5) ** 2
    b1 = 0.15 * np.sin(np.pi * np.clip((x - 0.5) / 0.32, 0, 1))
    b2 = 0.045 * np.sin(np.pi * np.clip((x - 0.82) / 0.18, 0, 1))
    out = np.where(x <= 0, 1 - (1 - x1) ** 3, np.where(x < 0.5, fall, np.where(x < 0.82, b1, np.where(x < 1, b2, 0.0))))
    return np.where(tau <= 0, 0.0, out)


# ---------------------------------------------------------------- audio
def pluck(freq, dur, dec, bright=1.0):
    """note douce de type marimba"""
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t)
    for m, amp, d in ((1, 1.0, 1), (2, 0.30 * bright, 1.7), (4.0, 0.22 * bright, 4.5), (9.2, 0.05 * bright, 9)):
        if freq * m < 15000:
            out += amp * np.sin(2 * np.pi * freq * m * t) * np.exp(-t * dec * d)
    return out * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.03)


def band(x, lo, hi):
    sp, fr = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(sp / (1 + (lo / np.maximum(fr, 0.05)) ** 4) / (1 + (fr / hi) ** 4), len(x))


def noise(n, lo, hi, seed):
    x = band(np.random.default_rng(seed).standard_normal(n), lo, hi)
    return x / np.abs(x).max()


def swish(dur, seed):
    """la lame : un souffle qui monte pendant le passage de la ligne, coupé net"""
    n = int(SR * dur)
    t = np.arange(n) / SR
    return noise(n, 2500, 9000, seed) * (t / dur) ** 2 * np.minimum(1, (dur - t) / 0.002)


def snip(seed):
    """la coupe : claquement sec"""
    n = int(SR * 0.09)
    t = np.arange(n) / SR
    x = noise(n, 1800, 12000, seed) * np.exp(-t * 85) + 0.5 * np.sin(2 * np.pi * 2600 * t) * np.exp(-t * 260)
    return x * np.minimum(1, t / 0.0004) * np.minimum(1, (0.09 - t) / 0.01)


def knock():
    """les morceaux se recollent : petit choc grave"""
    n = int(SR * 0.16)
    t = np.arange(n) / SR
    f = 95 + 110 * np.exp(-t * 60)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 38) * np.minimum(1, t / 0.001) * np.minimum(1, (0.16 - t) / 0.02)


def put(buf, t, snd, gain):
    """ajoute un son au temps t ; ce qui dépasse la fin revient au début : le son reboucle sans coupure"""
    n = len(buf)
    i = int(round(t * SR)) % n
    first = min(len(snd), n - i)
    buf[i:i + first] += snd[:first] * gain
    if first < len(snd):
        buf[:len(snd) - first] += snd[first:] * gain


def build_audio(sh):
    """renvoie (son stéréo de la durée exacte de la vidéo, mesures de contrôle)"""
    n = sh.nf * SR // FPS
    buf = np.zeros(n)
    for j, k in enumerate(sh.cuts):
        f = sh.root * 2 ** (SCALE[j] / 12)
        put(buf, k.t0, swish(k.sweep, 10 + j), 0.20)
        put(buf, k.t_split, snip(40 + j), 0.50)                               # une coupe nette à chaque division
        note = pluck(f, 1.8, 3.0) if j < 5 else pluck(f, 3.4, 1.3)            # dès 64 morceaux, la note tient jusqu'à la suivante
        put(buf, k.t_split, note, 0.60 * (sh.root / f) ** 0.3)                # une note qui monte à chaque fois
        put(buf, k.t_knock, knock(), 0.24)
    for i, sm in enumerate((0, 4, 7, 12, 16)):                                # accord final, majeur, un peu égrené
        put(buf, sh.t_rev + 0.02 * i, pluck(sh.root * 2 * 2 ** (sm / 12), 2.4, 1.8), 0.34)
    put(buf, sh.t_rev, pluck(sh.root / 2, 2.4, 1.5, 0.5), 0.42)
    for i in range(NCUT):                                                     # fermeture : la gamme redescend très vite
        f = sh.root * 2 ** (SCALE[NCUT - 1 - i] / 12)
        put(buf, float(sh.close_b[i]), pluck(f, 0.22, 24), 0.20 * (sh.root / f) ** 0.3)
    peak = float(np.abs(buf).max())
    buf *= CEIL / peak
    st = np.repeat(buf[:, None], 2, axis=1)

    def rms(a, b):
        seg = buf[int(max(a, 0) * SR):int(b * SR)]
        return 20 * math.log10(max(float(np.sqrt((seg ** 2).mean())), 1e-9))

    info = {"peak": float(np.abs(st).max()), "clipped": int((np.abs(st) >= 0.999).sum()), "rms": rms(0, sh.D),
            "first_second": rms(0, 1), "middle": rms(sh.cuts[6].t0, sh.cuts[11].t0), "end": rms(sh.t_rev, sh.D),
            "seam": abs(float(buf[0] - buf[-1]))}
    return st, info


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.round(st * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- rendu
G = {}
LINEAR = skia.SamplingOptions(skia.FilterMode.kLinear)
# l'ordre des octets (B, V, R, A) est imposé partout : l'ordre par défaut de skia dépend du système
BGRA = skia.kBGRA_8888_ColorType


def C(rgb, a=255):
    return skia.Color(int(min(255, max(0, rgb[0]))), int(min(255, max(0, rgb[1]))), int(min(255, max(0, rgb[2]))),
                      int(min(255, max(0, a))))


def to_image(rgb, rep_v=1, rep_u=1):
    """tableau RVB flottant (0..255) → image skia opaque, chaque case répétée rep_v x rep_u fois"""
    a = np.empty(rgb.shape[:2] + (4,), np.uint8)
    a[:, :, 2::-1] = np.clip(np.rint(rgb), 0, 255)
    a[:, :, 3] = 255
    if rep_v > 1:
        a = np.repeat(a, rep_v, axis=0)
    if rep_u > 1:
        a = np.repeat(a, rep_u, axis=1)
    return skia.Image.fromarray(np.ascontiguousarray(a), colorType=BGRA, alphaType=skia.kOpaque_AlphaType)


def grid_image(rgb):
    return to_image(rgb, TEX // rgb.shape[0], TEX // rgb.shape[1])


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


def runs(s):
    """découpe un texte en morceaux de lettres ('t') et en emojis ('e')"""
    out, cur = [], ""
    for ch in s.replace("\u00a0", " "):
        if ch in EMOJI:
            if cur:
                out.append(("t", cur))
            out.append(("e", ch))
            cur = ""
        elif ch != "\ufe0f":
            cur += ch
    if cur:
        out.append(("t", cur))
    return out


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
        G[key] = (path, px)
    return G[key]


def emoji_side(size):
    return size * 1.0


def measure(s, size):
    return sum(text_path(v, size)[1] if kind == "t" else (emoji_side(size) if G["emoji"].get(v) else 0.0)
               for kind, v in runs(s))


def draw_text(c, s, x, y, size, col=WHITE, alpha=1.0, scale=1.0, bob=0.0):
    """texte centré sur (x, y) ; y est le milieu des capitales. bob : décalage vertical des emojis seulement"""
    if alpha <= 0.003:
        return
    cap = font(size).getMetrics().fCapHeight
    c.save()
    c.translate(x, y)
    c.scale(scale, scale)
    c.translate(-measure(s, size) / 2, cap / 2)
    px = 0.0
    for kind, v in runs(s):
        if kind == "t":
            path, w = text_path(v, size)
            c.save()
            c.translate(px, 0)
            c.drawPath(path, skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha)))
            c.restore()
            px += w
        elif G["emoji"].get(v):
            e = emoji_side(size)
            c.drawImageRect(G["emoji"][v], skia.Rect.MakeXYWH(px, -cap / 2 - e / 2 + bob, e, e), LINEAR,
                            skia.Paint(Alphaf=float(alpha)))
            px += e
    c.restore()


def fit_text(s, max_w, max_h, max_size, max_lines):
    """coupe en lignes et choisit la plus grande taille qui tient : renvoie (lignes, taille)"""
    words = s.replace("\n", " ").split(" ")
    words = [w for w in words if w]
    best = None
    for n in range(1, min(max_lines, len(words)) + 1):
        w100, lines = None, None
        for cuts in itertools.combinations(range(1, len(words)), n - 1):     # toutes les coupes en n lignes
            parts = [" ".join(words[a:b]) for a, b in zip((0,) + cuts, cuts + (len(words),))]
            wm = max(measure(p, 100) for p in parts)
            if w100 is None or wm < w100:
                w100, lines = wm, parts
        size = min(max_size, 100 * max_w / w100, max_h / (n * LINE_H))
        if best is None or size > best[1] * 1.25:                            # une ligne de plus seulement si ça grossit bien
            best = (lines, size)
    return best


def draw_block(c, block, col, alpha=1.0, scale=1.0):
    lines, size = block
    yc = (TOP_Y0 + TOP_Y1) / 2
    c.save()
    c.translate(CX, yc)
    c.scale(scale, scale)
    for i, ln in enumerate(lines):
        draw_text(c, ln, 0, (i - (len(lines) - 1) / 2) * size * LINE_H, size, col, alpha)
    c.restore()


def init(sh, sharp, answer):
    G.clear()
    G.update(show=sh, face=load_face(), emoji={}, levels={})
    for ch, name in EMOJI.items():
        p = os.path.join(HERE, "emoji", name)
        if os.path.exists(p):
            G["emoji"][ch] = skia.Image.open(p)
        else:
            print(f"Attention : {p} manque, l'emoji ne sera pas dessiné.")
    G["out"] = np.zeros((H, W, 4), np.uint8)
    G["surface"] = skia.Surface(G["out"], colorType=BGRA, alphaType=skia.kPremul_AlphaType)
    G["sharp"] = to_image(sharp)
    G["question"] = fit_text(QUESTION, TEXT_W, TOP_Y1 - TOP_Y0, 92, 2)
    G["answer"] = fit_text(answer, TEXT_W, TOP_Y1 - TOP_Y0, 120, 3)
    G["cta_size"] = min(CTA_SIZE, CTA_SIZE * TEXT_W / measure(CTA, CTA_SIZE))


def level_image(k):
    if k not in G["levels"]:
        G["levels"][k] = grid_image(G["show"].lv[k])
    return G["levels"][k]


def square_rect(scale=1.0):
    h = SQ * scale / 2
    return skia.Rect.MakeLTRB(CX - h, CY - h, CX + h, CY + h)


def dashes(c, v0, v1, half, on, period, phase, col, alpha):
    """des traits tous identiques en travers d'une rangée : un seul trait épais, en pointillés"""
    p = skia.Paint(AntiAlias=True, Color=C(col, 255 * alpha), Style=skia.Paint.kStroke_Style, StrokeWidth=float(v1 - v0))
    p.setPathEffect(skia.DashPathEffect.Make([float(on), float(period - on)], float(phase)))
    c.drawLine(-half, (v0 + v1) / 2, half, (v0 + v1) / 2, p)


def draw_cut(c, k, t):
    """une découpe : la ligne passe, chaque rangée coupée s'écarte, sa couleur glisse, puis elle se recolle"""
    R, n = k.R, k.n
    s = SQ / n                                     # largeur d'un morceau avant la coupe
    tau = t - (k.t0 + k.sweep * (np.arange(R) + 1) / R)      # temps écoulé depuis que la lame a fini chaque rangée
    g = k.gap * gap_curve(tau, k)
    q = smooth(tau / k.glide)[:, None, None]
    tex = to_image(k.rep + (k.chi - k.rep) * q, TEX // R, TEX // (2 * n))
    edges = np.rint(np.arange(R + 1) * SQ / R) - SQ / 2      # bords de rangée sur des pixels entiers : aucun liseré
    key = np.round(g, 3)
    c.save()
    c.concat(k.matrix)
    r0 = 0
    while r0 < R:                                  # les rangées voisines de même écartement sont dessinées d'un coup
        r1 = r0 + 1
        while r1 < R and key[r1] == key[r0]:
            r1 += 1
        gg, v0, v1 = float(g[r0]), float(edges[r0]), float(edges[r1])
        half = (SQ + n * gg) / 2
        c.drawImageRect(tex, skia.Rect.MakeLTRB(0, r0 * TEX / R, TEX, r1 * TEX / R), skia.Rect.MakeLTRB(-half, v0, half, v1),
                        LINEAR)
        if gg > 0.02:                              # le fond apparaît dans chaque coupe
            dashes(c, v0, v1, half, gg, s + gg, gg + s / 2, BG, 1.0)
        r0 = r1
    # la ligne fine : elle avance dans la rangée en cours, puis s'éteint sur les rangées déjà coupées
    lw = min(4.0, max(1.2, 0.03 * s))
    under = s >= 40                                # liseré sombre : la ligne se voit aussi sur une couleur claire

    def blade(v0, v1, gg, a):
        per = s + gg
        half = n * per / 2
        if under:
            dashes(c, v0, v1, half, lw + 3, per, per / 2 + (lw + 3) / 2, (0, 0, 0), 0.32 * a)
        dashes(c, v0, v1, half, lw, per, per / 2 + lw / 2, LINE_COL, 0.96 * a)

    head = (t - k.t0) / k.sweep
    if 0 <= head < 1:
        r = min(R - 1, int(head * R))
        v = head * SQ - SQ / 2
        if v - edges[r] > 0.3:
            blade(float(edges[r]), v, 0.0, 1.0)
    for r in np.nonzero((tau >= 0) & (tau < BLADE_FADE))[0]:
        blade(float(edges[r]), float(edges[r + 1]), float(g[r]), 1 - float(tau[r]) / BLADE_FADE)
    c.restore()


def draw_closing(c, sh, t):
    """fermeture : les morceaux se regroupent deux par deux, très vite, jusqu'au carré d'une seule couleur"""
    i = sh.close_step(t)
    lvl = NCUT - i
    x = (t - sh.close_b[i]) / (sh.close_b[i + 1] - sh.close_b[i])
    chi, par = sh.lv[lvl], sh.lv[lvl - 1]
    rep = np.repeat(par, 2, axis=1 if chi.shape[1] > par.shape[1] else 0)
    p = (t - sh.t_close) / CLOSE_T
    rect = square_rect(1 - 0.035 * math.sin(math.pi * min(max(p, 0.0), 1.0)))
    c.drawImageRect(grid_image(chi + (rep - chi) * float(smooth(x))), rect, LINEAR)
    a = 1 - (t - sh.t_close) / 0.10
    if a > 0:
        c.drawImageRect(G["sharp"], rect, LINEAR, skia.Paint(Alphaf=float(a)))


def draw_square(c, sh, t):
    if t >= sh.t_close:
        draw_closing(c, sh, t)
        return
    k = sh.cuts[sh.cut_index(t)]
    if t < k.t0 + k.L:
        draw_cut(c, k, t)
        return
    c.drawImageRect(level_image(k.level), square_rect(), LINEAR)
    if t > sh.t_rev:                               # à la fin : l'image nette
        c.drawImageRect(G["sharp"], square_rect(), LINEAR, skia.Paint(Alphaf=float(smooth((t - sh.t_rev) / REVEAL_FADE))))


def draw_hud(c, sh, t):
    # la question, remplacée par la réponse pendant 1,5 s
    if t < sh.t_rev:                               # elle s'efface juste avant : jamais les deux textes ensemble
        qa = min(1.0, (sh.t_rev - t) / 0.12)
    else:
        qa = float(smooth((t - sh.t_close - 0.25) / 0.30))
    draw_block(c, G["question"], WHITE, qa)
    if sh.t_rev <= t < sh.t_close:
        u = t - sh.t_rev
        pop = 1 + 0.30 * math.exp(-u * 16) * math.cos(u * 24) - 0.30 * math.exp(-u * 30)
        draw_block(c, G["answer"], ANSWER_COL, min(1.0, u / 0.08, (sh.t_close - t) / 0.10), pop)
    # le compteur de morceaux
    lvl = sh.level(t)
    num, label = count_text(2 ** lvl), "morceaux" if lvl else "morceau"
    pop = 1.0
    if t < sh.t_rev and lvl:
        u = t - sh.cuts[lvl - 1].t_split
        pop = 1 + 0.24 * (1 - min(1.0, u / 0.22)) ** 2
    wn, wl, sp = measure(num, COUNT_SIZE), measure(label, LABEL_SIZE), 18
    x0 = CX - (wn + sp + wl) / 2
    cap_n, cap_l = font(COUNT_SIZE).getMetrics().fCapHeight, font(LABEL_SIZE).getMetrics().fCapHeight
    draw_text(c, num, x0 + wn / 2, COUNT_Y, COUNT_SIZE, WHITE, 1.0, pop)
    draw_text(c, label, x0 + wn + sp + wl / 2, COUNT_Y + cap_n / 2 - cap_l / 2, LABEL_SIZE, SOFT)
    # « Ta réponse en commentaire » : arrive à 256 morceaux, repart avec la fermeture
    if t >= sh.t_cta:
        u = t - sh.t_cta
        a = min(float(smooth(u / 0.30)), 1 - float(smooth((t - sh.t_close) / 0.20)))
        rise = 16 * (1 - float(smooth(u / 0.35)))
        bob = 6 * math.sin(2 * math.pi * 1.1 * u) ** 2
        draw_text(c, CTA, CX, CTA_Y + rise, G["cta_size"], WHITE, a, 1.0, bob)


def frame(f):
    sh = G["show"]
    t = sh.wrap(f / FPS)
    c = G["surface"].getCanvas()
    c.clear(C(BG))
    draw_square(c, sh, t)
    draw_hud(c, sh, t)
    return G["out"]


def save_png(arr, path):
    data = skia.Image.fromarray(arr, colorType=BGRA).encodeToData()
    with open(path, "wb") as fh:
        fh.write(bytes(data))


def preview(sh, path, title):
    """une seule planche : l'image à 1, 16, 64, 256, 1024 et 16 384 morceaux"""
    levels, tile, gap, m, head, lab = (0, 4, 6, 8, 10, 14), 512, 28, 40, 86, 64
    bw, bh = 2 * m + 3 * tile + 2 * gap, head + 2 * (tile + lab) + gap + m
    out = np.zeros((bh, bw, 4), np.uint8)
    c = skia.Surface(out, colorType=BGRA, alphaType=skia.kPremul_AlphaType).getCanvas()
    c.clear(C(BG))
    size = min(34, 34 * (bw - 2 * m) / max(measure(title, 34), 1))
    draw_text(c, title, bw / 2, head / 2 + 4, size, SOFT)
    for i, lvl in enumerate(levels):
        x, y = m + (i % 3) * (tile + gap), head + (i // 3) * (tile + lab + gap)
        g = sh.lv[lvl]
        c.drawImageRect(to_image(g, tile // g.shape[0], tile // g.shape[1]), skia.Rect.MakeXYWH(x, y, tile, tile),
                        skia.SamplingOptions())
        n = 2 ** lvl
        draw_text(c, f"{count_text(n)} morceau{'x' if n > 1 else ''}", x + tile / 2, y + tile + lab / 2 + 2, 36, WHITE)
    save_png(out, path)


# ---------------------------------------------------------------- programme
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="l'image à faire deviner : JPG, PNG ou WEBP")
    ap.add_argument("--answer", default=None, help="la réponse affichée à la fin, par exemple \"UN TIGRE\"")
    ap.add_argument("--focus", default="0.5,0.5", help="point gardé au centre du carré : fractions (0.5,0.4) ou pixels")
    ap.add_argument("--zoom", type=float, default=1.0, help="1 = le plus grand carré possible, 2 = deux fois plus serré")
    ap.add_argument("--duration", type=float, default=D_DEFAULT, help=f"durée en secondes ({D_DEFAULT:g} par défaut, 28 à 32 conseillé)")
    ap.add_argument("--seed", type=int, default=0, help="sens des découpes et tonalité")
    ap.add_argument("--frames", default=None,
                    help="exporte des images PNG sans ffmpeg : secondes séparées par des virgules, ou c1 à c14 (découpe "
                         "en cours), answer (réponse), close (fermeture), last (dernière image)")
    ap.add_argument("--wav", default=None, help="exporte le son seul en WAV, sans ffmpeg")
    ap.add_argument("--preview", nargs="?", const="", default=None, metavar="PLANCHE.png",
                    help="écrit seulement une planche PNG avec l'image à 1, 16, 64, 256, 1024 et 16 384 morceaux")
    ap.add_argument("--out", default=None, help="nom du mp4 (par défaut : <image>_split.mp4)")
    a = ap.parse_args()
    if not D_MIN <= a.duration <= D_MAX:
        die(f"--duration doit être entre {D_MIN:g} et {D_MAX:g} secondes.")
    stem = re.sub(r"[^\w-]+", "_", os.path.splitext(os.path.basename(a.image))[0]).strip("_") or "image"
    work, sharp, notes = load_image(a.image, parse_focus(a.focus), a.zoom)
    print("Image : " + "\n        ".join(notes), flush=True)
    sh = Show(work, a.duration, a.seed)
    if a.preview is not None:
        init(sh, sharp, a.answer or "?")
        path = a.preview or f"{stem}_preview.png"
        preview(sh, path, f"{os.path.basename(a.image)}   cadrage {a.focus}   zoom {a.zoom:g}")
        print("Planche écrite :", path)
        return
    if not a.answer or not a.answer.strip():
        die("--answer manque : la réponse affichée à la fin, par exemple --answer \"UN TIGRE\".")
    init(sh, sharp, a.answer.strip())
    print(sh.describe(), flush=True)
    lines, size = G["answer"]
    print(f"Réponse : {' / '.join(lines)} (taille {size:.0f})" + ("  attention : très longue, peu lisible" if size < 44 else ""),
          flush=True)
    if a.wav:
        os.makedirs(os.path.dirname(os.path.abspath(a.wav)), exist_ok=True)
        st, info = build_audio(sh)
        write_wav(a.wav, st)
        print(f"Son écrit : {a.wav} ({len(st) / SR:.3f} s)")
        print(f"  crête {20 * math.log10(info['peak']):.2f} dB, {info['clipped']} échantillon saturé, raccord de boucle "
              f"{info['seam']:.4f}")
        print(f"  niveau moyen {info['rms']:.1f} dB, première seconde {info['first_second']:.1f} dB, milieu "
              f"{info['middle']:.1f} dB, fin {info['end']:.1f} dB")
    if a.frames:
        folder = f"frames_{stem}"
        os.makedirs(folder, exist_ok=True)
        special = {"last": sh.nf - 1, "answer": int(round((sh.t_rev + 0.8) * FPS)),
                   "close": int(round((sh.t_close + 0.55 * CLOSE_T) * FPS))}
        for j, k in enumerate(sh.cuts):            # c8 : la découpe 8 en cours, morceaux écartés
            special[f"c{j + 1}"] = int(round(max(0.0, k.t0 + k.sweep + k.open) * FPS))
        for tok in a.frames.split(","):
            tok = tok.strip().lower()
            if tok in special:
                f = special[tok]
            else:
                try:
                    f = int(round(float(tok) * FPS))
                except ValueError:
                    die(f"--frames : « {tok} » n'est ni un temps en secondes ni c1 à c{NCUT}, answer, close, last.")
            f = min(max(f, 0), sh.nf - 1)
            path = os.path.join(folder, f"{stem}_{f:05d}_{f / FPS:06.3f}s.png")
            save_png(frame(f), path)
            print("Image écrite :", path, flush=True)
    if a.wav or a.frames:
        return
    out = a.out or f"{stem}_split.mp4"
    if not shutil.which("ffmpeg"):
        die("ffmpeg est introuvable : le mp4 ne peut pas être écrit ici. "
            "Sans ffmpeg, utiliser --frames (images PNG), --wav (son) ou --preview (planche).")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        st, info = build_audio(sh)
        write_wav(wav, st)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium",
             "-crf", "18", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
            stdin=subprocess.PIPE)
        for i in range(sh.nf):
            ff.stdin.write(frame(i).tobytes())
            if i % 300 == 0:
                print(f"  image {i}/{sh.nf}", flush=True)
        ff.stdin.close()
        if ff.wait():
            die("ffmpeg a échoué.")
    print(f"Vidéo écrite : {out} ({sh.D:.2f} s, graine {sh.seed})")


if __name__ == "__main__":
    main()
