"""
Simulation du duel, version 2 : le nombre de billes augmente à chaque rebond.

  couloir 0 : +100 billes à chaque rebond (100, 200, 300...).
  couloir 1 : ×2 billes à chaque rebond (1, 2, 4, 8...).

Chaque bille qui tape enlève 1 point à la barrière. 25 barrières fines : 25, 50, 75... 625 points.
Quand une barrière casse, les billes suivantes passent et tapent celle d'après.
Le rythme de chaque rebond est tiré au sort par la graine : c'est ce qui décide du gagnant
(réglé pour environ une chance sur deux).   python duel_sim_v2.py cherche les parties serrées.
"""
import heapq
import sys

import numpy as np

NB = 25
HP = [25 * (k + 1) for k in range(NB)]
THICK = [10 + 9 * k / (NB - 1) for k in range(NB)]
TOP = [700 + 32.6 * k for k in range(NB)]    # dessus de chaque barrière, à l'écran
LX = [(70, 490), (520, 940)]                 # bords des deux couloirs
Y0, Y1 = 490, 1520                           # haut et bas des couloirs
PERIOD = [1.63, 1.543]                       # temps moyen entre deux rebonds
FIRST = [0.12, 0.45]                         # premier choc de chaque côté
VP = 900.0                                   # vitesse des billes qui passent une barrière cassée
OUT = 2500.0                                 # après la victoire, les billes sortent par le bas


def count(lane, n):
    """nombre de billes du rebond numéro n (à partir de 0)"""
    return 100 * (n + 1) if lane == 0 else 2 ** n


def waves(lane, rng):
    """début de chaque vague de chocs, et étalement des billes dans la vague"""
    t = FIRST[lane] + np.concatenate([[0], np.cumsum(PERIOD[lane] * rng.uniform(0.9, 1.1, 15))])
    return t, [0.10 + 0.50 * min(1.0, count(lane, n) / 1300) ** 0.6 for n in range(16)]


def play(lane, seed, full=True):
    """vols de toutes les billes, chocs et instant où la dernière barrière casse"""
    rng = np.random.default_rng([seed, lane])
    tw, spread = waves(lane, rng)
    lo, hi = LX[lane][0] + 16, LX[lane][1] - 16
    hp, k, n = list(HP), 0, 0
    m = count(lane, 0)
    x1 = rng.uniform(lo + 10, hi - 10, m) if m > 1 else np.array([lo + 0.62 * (hi - lo)])
    t1 = tw[0] + rng.random(m) * spread[0] * (m > 1)
    apex = rng.uniform(515, 610, m)
    fl = [np.stack([t1 - 0.62, x1 + rng.uniform(-60, 60, m), apex, apex, np.zeros(m), t1, x1, np.full(m, 9.0)])]
    hits, breaks, flights, win = [], [], [], None
    while win is None:
        f = fl[-1]
        te, ye = np.zeros(m), np.zeros(m)
        q = [(float(t), i, k) for i, t in enumerate(f[5])]     # (instant, bille, barrière visée)
        k0, t_hit = k, []
        vp = (VP * rng.uniform(0.6, 1.3, m)).tolist()          # chaque bille tombe à sa vitesse
        heapq.heapify(q)
        while q:
            t, i, j = heapq.heappop(q)
            if j < k:                                          # barrière déjà cassée : la bille continue
                if k == NB:
                    te[i], ye[i] = t + (OUT - TOP[j]) / vp[i], OUT
                else:
                    heapq.heappush(q, (t + (TOP[k] - TOP[j]) / vp[i], i, k))
                continue
            te[i], ye[i] = t, TOP[k]
            hp[k] -= 1
            t_hit.append((t, float(f[6][i]), TOP[k], n, k, hp[k]))
            if hp[k] == 0:
                breaks.append((t, float(f[6][i]), k, n))
                k += 1
                if k == NB:
                    win = t
        flights.append(np.concatenate([f, [te, ye, np.full(m, TOP[k0])]]))
        hits += t_hit
        # rebond : chaque bille repart d'où elle a tapé, les nouvelles naissent sur un choc
        nxt = count(lane, n + 1)
        par = np.arange(m) if lane == 0 else np.repeat(np.arange(m), 2)
        if lane == 0:
            par = np.concatenate([par, rng.integers(0, m, 100)])
        new = np.concatenate([np.zeros(m), np.ones(nxt - m)]) if lane == 0 else np.tile([0.0, 1.0], m)
        ty = TOP[min(k, NB - 1)]
        t0, xs, ys = te[par], f[6][par], ye[par]
        land = tw[n + 1] + rng.random(nxt) * spread[n + 1]
        land = np.maximum(land, t0 + 0.55)
        x2 = xs + rng.uniform(-150, 150, nxt)
        x2 = np.where(x2 < lo, 2 * lo - x2, np.where(x2 > hi, 2 * hi - x2, x2))
        top = np.maximum(ys - rng.uniform(70, 260 if nxt > 8 else 170, nxt), 515)
        fl.append(np.stack([t0, xs, ys, top, (land - t0) * 0.56, land, x2, np.where(new > 0, t0, -9.0)]))
        if win is None:
            m, n = nxt, n + 1
        else:                                                  # dernier vol : les billes tombent hors de l'écran
            g = fl[-1][:, ys < OUT]                            # sans celles qui sont déjà sorties
            nxt = g.shape[1]
            flights.append(np.concatenate([g, [g[5] + (OUT - TOP[-1]) / 1400, np.full(nxt, OUT), np.full(nxt, TOP[-1])]]))
    # colonnes : t0, x0, y0, sommet, montée, t1 prévu, x1, naissance, fin, y fin, y prévu
    return np.concatenate(flights, 1), np.array(hits), breaks, win


def where(F, t):
    """positions (x, y du bas) et naissance de toutes les billes en l'air à l'instant t"""
    A = F[:, (F[0] <= t) & (t < F[8])]
    t0, x0, y0, top, tu, t1, x1, born, te, ye, yt = A
    dt = t - t0
    up = top + (y0 - top) * (1 - dt / np.maximum(tu, 1e-6)) ** 2
    dn = top + (yt - top) * ((dt - tu) / np.maximum(t1 - t0 - tu, 1e-6)) ** 2
    v = (ye - yt) / np.maximum(te - t1, 1e-6)
    y = np.where(t >= t1, yt + v * (t - t1), np.where(dt < tu, up, dn))
    return x0 + (x1 - x0) * np.clip(dt / (t1 - t0), 0, 1), y, born


if __name__ == "__main__":
    wins, best = [0, 0], []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 400):
        a, b = play(0, seed), play(1, seed)
        m = a[3] - b[3]
        wins[int(m > 0)] += 1
        if abs(m) < 0.2:
            miss = int(sum(HP) - (a[1][:, 0] <= b[3]).sum()) if m > 0 else int(sum(HP) - (b[1][:, 0] <= a[3]).sum())
            best.append((round(m, 3), seed, miss, round(min(a[3], b[3]), 2)))
    print("victoires +100 / x2 :", wins)
    print("serrées (avance de x2, graine, chocs manquants, fin) :", *sorted(best), sep="\n  ")
