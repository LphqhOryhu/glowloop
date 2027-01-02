"""
Simulation du duel, version 8 (épisode 7) : le voleur.

  couloir 0 : 1000 billes, mais l'autre équipe lui en vole 100 à chaque rebond.
  couloir 1 : 100 billes, plus les 100 volées à chaque rebond. Elles traversent vraiment d'un couloir à l'autre.

Chaque bille qui tape enlève 1 point à la barrière. 30 barrières fines, de 60 à 303 points.
Quand une barrière casse, les billes suivantes passent et tapent celle d'après.
Le rythme de chaque rebond est tiré au sort par la graine : c'est ce qui décide du gagnant
(réglé pour environ une chance sur deux).   python duel_sim_v8.py cherche les parties serrées.
"""
import heapq
import sys

import numpy as np

NB = 30
HP = [round(60 + 8.38 * k) for k in range(NB)]
THICK = [8 + 8 * k / (NB - 1) for k in range(NB)]
TOP = [700 + 27.4 * k for k in range(NB)]    # dessus de chaque barrière, à l'écran
LX = [(70, 490), (520, 940)]                 # bords des deux couloirs
Y0, Y1 = 490, 1520                           # haut et bas des couloirs
PERIOD = [1.36, 1.28]                       # temps moyen entre deux rebonds
FIRST = [0.06, 0.35]                         # premier choc de chaque côté
START, STEAL = [1000, 100], 100              # billes au départ, billes volées à chaque rebond
VP = 900.0                                   # vitesse des billes qui passent une barrière cassée
OUT = 2500.0                                 # après la victoire, les billes sortent par le bas


def spread(m):
    """étalement d'une vague de m billes, en secondes"""
    return 0.10 + 0.50 * min(1.0, m / 1300) ** 0.6


def play(lane, seed, stolen=None):
    """vols de toutes les billes, chocs, barrières cassées, victoire, billes de chaque vague, billes volées (instant, x, y, vague)"""
    rng = np.random.default_rng([seed, lane])
    tw = FIRST[lane] + np.concatenate([[0], np.cumsum(PERIOD[lane] * rng.uniform(0.9, 1.1, 30))])
    lo, hi = LX[lane][0] + 16, LX[lane][1] - 16
    hp, k, n = list(HP), 0, 0
    m = START[lane]
    x1 = rng.uniform(lo + 10, hi - 10, m)
    t1 = tw[0] + rng.random(m) * spread(m)
    apex = rng.uniform(250 if m > 500 else 515, 610, m)      # les 1000 billes arrivent en pluie
    fl = [np.stack([t1 - 0.62, x1 + rng.uniform(-60, 60, m), apex, apex, np.zeros(m), t1, x1, np.full(m, 9.0)])]
    hits, breaks, flights, win, counts = [], [], [], None, [m]
    dead = []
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
        keep = np.arange(m)
        bt = bx = by = np.zeros(0)
        if lane == 0 and win is None:                          # 100 billes partent chez le voleur
            keep = rng.permutation(m)
            out, keep = keep[:STEAL], keep[STEAL:]
            dead += list(zip(te[out], f[6][out], ye[out], np.full(STEAL, n)))
        elif lane == 1:                                        # les billes volées arrivent de l'autre couloir
            bt, bx, by = stolen[stolen[:, 3] == n][:, :3].T
        extra = len(bt)
        nxt = len(keep) + extra
        new = np.concatenate([np.zeros(len(keep)), np.ones(extra)])
        t0, xs, ys = np.concatenate([te[keep], bt]), np.concatenate([f[6][keep], bx]), np.concatenate([ye[keep], by])
        land = tw[n + 1] + rng.random(nxt) * spread(nxt)
        if win is not None:                                    # fini : tout retombe plus vite et sort de l'écran
            land = win + 0.6 + 0.3 * (land - tw[n + 1]) / spread(nxt)
        land = np.maximum(land, t0 + 0.55)
        x2 = xs + rng.uniform(-150, 150, nxt)
        if lane == 1:
            x2 = np.where(new > 0, rng.uniform(lo, hi, nxt), x2)
        x2 = np.where(x2 < lo, 2 * lo - x2, np.where(x2 > hi, 2 * hi - x2, x2))
        top = np.maximum(np.minimum(ys, TOP[min(k, NB - 1)]) - rng.uniform(70, 260, nxt), 515)
        fl.append(np.stack([t0, xs, ys, top, (land - t0) * 0.56, land, x2, np.where(new > 0, t0, -9.0)]))
        if win is None:
            m, n = nxt, n + 1
            counts.append(m)
        else:                                                  # dernier vol : les billes tombent hors de l'écran
            g = fl[-1][:, ys < OUT]                            # sans celles qui sont déjà sorties
            nxt = g.shape[1]
            flights.append(np.concatenate([g, [g[5] + (OUT - TOP[-1]) / 1400, np.full(nxt, OUT), np.full(nxt, TOP[-1])]]))
    # colonnes : t0, x0, y0, sommet, montée, t1 prévu, x1, naissance, fin, y fin, y prévu
    return np.concatenate(flights, 1), np.array(hits), breaks, win, counts, np.array(dead)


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


def duel(seed):
    a = play(0, seed)
    return a, play(1, seed, a[5])


if __name__ == "__main__":
    wins, best = [0, 0], []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 400):
        r = duel(seed)
        m = r[0][3] - r[1][3]
        win = int(m > 0)
        wins[win] += 1
        if abs(m) < 0.15:
            end = r[win][3]
            miss = int(sum(HP) - (r[1 - win][1][:, 0] <= end).sum())
            T = np.arange(0, end, 0.05)                        # avance du couloir 0, en barrières
            lead = [int(sum(b[0] <= t for b in r[0][2]) - sum(b[0] <= t for b in r[1][2])) for t in T]
            best.append((round(m, 3), seed, miss, round(end, 2), "avance max", max(lead), "retard max", min(lead), r[0][4][-1], r[1][4][-1]))
    print("victoires volé / voleur :", wins)
    print("serrées (avance du voleur, graine, chocs manquants, fin) :", *sorted(best), sep="\n  ")
