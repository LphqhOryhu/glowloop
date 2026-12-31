"""
Simulation du duel : deux balles, les mêmes 5 barrières (1000 à 5000 points), deux règles.

  couloir 0 : chaque rebond enlève 1000 points.
  couloir 1 : chaque rebond enlève 2 fois plus que le précédent (1, 2, 4, 8...).

La force qui reste après une barrière cassée traverse et tape la suivante.
La hauteur et la direction de chaque rebond sont tirées au sort par la graine :
c'est ce qui décide du gagnant (réglé pour environ une chance sur deux).   python duel_sim.py cherche les parties serrées.
"""
import math

import numpy as np

HP = [1000, 2000, 3000, 4000, 5000]
TOP = [790, 945, 1100, 1255, 1410]          # dessus de chaque barrière, à l'écran
LX = [(70, 490), (520, 940)]                # bords des deux couloirs
Y0, Y1 = 490, 1520                          # haut et bas des couloirs
GU, GD = 490.0, 1350.0                      # montée douce, chute plus sèche
VP = 1500.0                                 # vitesse de la balle qui traverse
BOUNCE = [(146, 216), (175, 237)]             # hauteur des rebonds : la balle ×2 monte plus haut, donc tape un peu moins souvent
FIRST = (0.14, 0.62)                        # premier choc de chaque balle


def power(lane, n):
    """force du choc numéro n (à partir de 0)"""
    return 1000 if lane == 0 else 2 ** n


def radius(lane, n):
    return 28.0 if lane == 0 else 13.0 + 2.2 * min(n, 13)


def play(lane, rng):
    """renvoie (segments du mouvement, chocs, instant où la dernière barrière casse)"""
    lo, hi = LX[lane][0] + 50, LX[lane][1] - 50
    hp, k, n = list(HP), 0, 0
    x, vx = rng.uniform(lo + 60, hi - 60), rng.choice([-1, 1]) * rng.uniform(90, 200)
    td = math.sqrt(2 * 215 / GD)
    t = FIRST[lane]
    segs = [("fly", t - td, t, TOP[0] - 215, 0.0, td, TOP[0], x - vx * td, vx, 0)]
    hits = []

    def xat(x0, v, dt):
        w = (x0 - lo + v * dt) % (2 * (hi - lo))
        return lo + (w if w <= hi - lo else 2 * (hi - lo) - w)

    x = xat(segs[0][7], vx, td)
    while True:
        p = power(lane, n)
        first = True
        while True:                                       # un choc, puis la traversée s'il reste de la force
            d = min(p, hp[k])
            hp[k] -= d
            p -= d
            broke = hp[k] == 0
            hits.append(dict(t=t, x=x, y=TOP[k], n=n, k=k, dmg=d, left=hp[k], broke=broke, first=first))
            first = False
            y = TOP[k]
            if not broke:
                break
            k += 1
            if k == len(HP):
                segs.append(("pierce", t, t + 9, y, 0, 0, 0, x, 0.0, n))
                return segs, hits, t
            if p == 0:
                break
            dt = (TOP[k] - y) / VP
            segs.append(("pierce", t, t + dt, y, 0, 0, TOP[k], x, 0.0, n))
            t += dt
        n += 1
        h = rng.uniform(*BOUNCE[lane])
        vx = rng.choice([-1, 1]) * rng.uniform(70, 230)
        tu, td = math.sqrt(2 * h / GU), math.sqrt(2 * (h + TOP[k] - y) / GD)
        segs.append(("fly", t, t + tu + td, y - h, tu, td, TOP[k], x, vx, n))
        x = xat(x, vx, tu + td)
        t += tu + td


def where(segs, lane, t):
    """(x, bas de la balle, numéro du prochain choc) à l'instant t"""
    s = segs[0]
    for q in segs:
        if q[1] <= t:
            s = q
    kind, t0, _, apex, tu, td, y1, x0, vx, n = s
    lo, hi = LX[lane][0] + 50, LX[lane][1] - 50
    dt = t - t0
    if kind == "pierce":
        return x0, apex + VP * dt, n
    dt = max(dt, 0.0)
    w = (x0 - lo + vx * dt) % (2 * (hi - lo))
    x = lo + (w if w <= hi - lo else 2 * (hi - lo) - w)
    y = apex + (0.5 * GU * (tu - dt) ** 2 if dt < tu else 0.5 * GD * (dt - tu) ** 2)
    return x, min(y, y1), n


def duel(seed):
    rng = np.random.default_rng(seed)
    return [play(lane, rng) for lane in (0, 1)]


if __name__ == "__main__":
    wins, best = [0, 0], []
    for seed in range(20000):
        a, b = duel(seed)
        wins[b[2] < a[2]] += 1
        m = a[2] - b[2]                                   # avance de la balle ×2 à l'arrivée
        if abs(m) < 0.13:
            ta, tb = (np.array([h["t"] for h in d[1] if h["first"]]) for d in (a, b))
            gap = np.sort(np.abs(ta[:, None] - tb[None, :]).min(1))[:3]     # chocs simultanés : moins lisibles
            best.append((round(float(gap.sum()), 3), seed, round(m, 3), round(min(a[2], b[2]), 2)))
    print("victoires +1000 / x2 :", wins)
    print("les plus lisibles (écart, graine, avance de x2, fin) :", *sorted(best, reverse=True)[:14], sep="\n  ")
