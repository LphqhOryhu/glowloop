"""
Simulation de bille_pique_v4.py (numpy seul).

Une barre tourne dans un cercle, du centre jusqu'au bord, et pousse les billes. Elle traverse la paroi du couloir
et le pique, qui n'arrêtent que les billes. Le long du bord, un tapis emmène les billes dans le couloir, deux par deux, jusqu'à un pique. Chaque bille piquée se casse en deux, et les deux
repartent dans l'arène. Quand les billes sont trop serrées, l'arène cède : c'est la simulation qui décide quand.
"""
import math

import numpy as np

FPS, SUB = 60, 8
R = 450.0                        # paroi
RAD = 13.0                       # toutes les billes ont la même taille
SIDE = RAD + 0.8                 # deux files dans le couloir, de part et d'autre du milieu
RL = R - 5 - RAD - 1.5 - SIDE    # milieu du couloir
RG = RL - SIDE - RAD - 5                # rail intérieur du couloir
GT = 3.5                         # demi-épaisseur du rail
RIN = RG - GT - RAD              # une bille de l'arène ne va pas plus loin devant le rail
TIP = math.radians(-91)          # pointe du pique (le couloir tourne dans le sens des aiguilles d'une montre)
SPIKE = math.radians(13)         # longueur du pique
END = TIP + SPIKE + math.radians(5)      # fin du bloc qui porte le pique
LANE = math.radians(150)         # longueur du couloir
START = TIP - LANE
NB, OMEGA, BW = 1, 1.7, 14.0     # une seule barre, du centre au bord : nombre, vitesse (rad/s), demi-épaisseur
BR = R - 3 - BW                  # bout de l'axe de la barre : elle touche le cercle
HUB = 34.0
BELT = 860.0                     # vitesse du tapis (px/s)
N_FREE, N_LANE = 130, 16
PRESS = 0.72                      # pression moyenne (px de chevauchement par bille) qui fait céder l'arène


def bar_angle(t):
    return OMEGA * t + 0.35


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pairs(P, reach):
    """paires de billes proches, par cases"""
    cx, cy = ((P + R + 100) // reach).astype(int).T
    key = cx * 1000 + cy
    order = np.argsort(key, kind="stable")
    ks, ii, jj = key[order], [], []
    for off in (0, 1, 999, 1000, 1001):
        lo, hi = np.searchsorted(ks, ks + off, "left"), np.searchsorted(ks, ks + off, "right")
        if off == 0:
            lo = np.arange(len(ks)) + 1
        n = np.maximum(hi - lo, 0)
        i = np.repeat(np.arange(len(ks)), n)
        ii.append(i)
        jj.append(np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n))
    ii, jj = order[np.concatenate(ii)], order[np.concatenate(jj)]
    m = ((P[ii] - P[jj]) ** 2).sum(1) < reach ** 2
    return ii[m], jj[m]


def simulate(seed=0, max_t=45.0, log=False):
    rng = np.random.default_rng(seed)
    r = RAD
    stop = TIP - 2.0 / RL                         # angle où la bille s'empale
    P, lane, side = [], [], []                     # side : file de la bille (+1 vers le bord, -1 vers le centre)
    for j in range(N_LANE):                        # le couloir est déjà plein : la première touche tout de suite
        a = stop - (0.12 * BELT + 19 * j * (1 + 0.05 * j)) / RL
        q = RL + SIDE * (1 if j % 2 else -1)
        P.append((math.cos(a) * q, math.sin(a) * q))
        lane.append(True)
        side.append(1.0 if j % 2 else -1.0)
    while len(P) < N_LANE + N_FREE:
        a, q = rng.uniform(-math.pi, math.pi), rng.uniform(110, RIN - 20)
        p = np.array([math.cos(a), math.sin(a)]) * q
        d = wrap(a - bar_angle(0) - np.arange(NB) * 2 * math.pi / NB)
        if np.abs(d).min() * q > r + BW + 6 and all(math.dist(p, o) > 2.15 * r for o in P):
            P.append(tuple(p))
            lane.append(False)
            side.append(0.0)
    P, lane, side = np.array(P), np.array(lane), np.array(side)
    n0 = len(P)
    V = np.zeros((n0, 2))
    ids, born, free = np.arange(n0), np.full(n0, -9.0), np.zeros(n0, bool)
    held = {}                                      # billes empalées, une par file : file -> (bille, instant, durée)
    turn = 1.0
    count, nid, dt, press = 0, n0, 1.0 / (FPS * SUB), 0.0
    frames, hits, pr, full = [], [], [], None

    for f in range(int(max_t * FPS)):
        cr = np.zeros(len(P), np.float32)          # avancement des craquelures
        for i, t0, hold in held.values():
            cr[ids == i] = min(1.0, (f / FPS - t0) / hold)
        frames.append((P.copy(), ids.copy(), cr))
        pr.append(press)
        if full is not None and f - full >= 5:
            break
        for s in range(SUB):
            t = f / FPS + s * dt
            if s % 4 == 0 or len(P) != count:
                count = len(P)
                ii, jj = pairs(P, 2 * r + 13)
                m = ~((free[ii] & lane[jj]) | (free[jj] & lane[ii]))      # les nouvelles billes sautent la file
                ii, jj = ii[m], jj[m]
            rho = np.maximum(np.hypot(P[:, 0], P[:, 1]), 1e-3)
            er = P / rho[:, None]
            et = np.stack([-er[:, 1], er[:, 0]], 1)
            belt = (rho > RG) & ~free
            # le sol freine, les barres entraînent un peu, la rotation chasse vers la paroi
            want = et * (0.45 * OMEGA * rho)[:, None] + er * 130
            want[belt] = et[belt] * BELT + er[belt] * 60
            V += (want - V) * (dt * np.where(belt, 30.0, np.where(t - born < 0.35, 1.5, 3.0)))[:, None]
            Q = P + V * dt
            tot = 0.0
            for it in range(3):                    # contacts entre billes
                d = Q[jj] - Q[ii]
                L = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-3)
                pen = 2 * r - L
                m = pen > 0
                c = d[m] / L[m, None] * (np.minimum(pen[m], 6) * 0.42)[:, None]
                for ax in (0, 1):
                    Q[:, ax] += np.bincount(jj[m], c[:, ax], len(Q)) - np.bincount(ii[m], c[:, ax], len(Q))
                tot = float(np.maximum(pen, 0)[~(lane[ii] | lane[jj])].sum())
                # barres
                th0 = bar_angle(t + dt)
                for b in range(NB):
                    a = th0 + b * 2 * math.pi / NB
                    ux, uy = math.cos(a), math.sin(a)
                    s0 = np.clip(Q[:, 0] * ux + Q[:, 1] * uy, 0, BR)
                    dx, dy = Q[:, 0] - s0 * ux, Q[:, 1] - s0 * uy
                    L = np.maximum(np.hypot(dx, dy), 1e-3)
                    pen = np.clip(r + BW - L, 0, 7)
                    pen[lane] = np.minimum(pen[lane], 1.5)     # dans le couloir, elle pousse sans écraser
                    Q[:, 0] += dx / L * pen
                    Q[:, 1] += dy / L * pen
                # moyeu, rail, paroi
                rho = np.maximum(np.hypot(Q[:, 0], Q[:, 1]), 1e-3)
                th = np.arctan2(Q[:, 1], Q[:, 0])
                along = (th - START) % (2 * np.pi)
                rail = along < END - START
                if it == 0:
                    for h in np.nonzero(~lane & ~free & (rho > RG) & (along < LANE * 0.5))[0]:
                        lane[h], side[h], turn = True, turn, -turn         # une bille sur deux par file
                    mine = RL + side * SIDE
                out = RIN + (RL - RIN) * np.clip(1 - (t - born) / 0.07, 0, 1)      # les nouvelles billes rentrent vite
                lim = np.where(rail & ~lane, np.where(free, out, RIN), R - 5 - r)
                new = np.clip(rho, HUB + r, lim)
                new = np.where((rho > lim) & (rho - lim > 6), rho - 6, new)      # on y revient en douceur
                new = np.where(lane, np.clip(rho + np.clip(mine - rho, -0.35, 0.35), RG + GT + r, R - 5 - r), new)
                Q *= (new / rho)[:, None]
            # entrée du couloir : le bout du rail trie les billes
            tx, ty = RG * math.cos(START), RG * math.sin(START)
            dx, dy = Q[:, 0] - tx, Q[:, 1] - ty
            L = np.maximum(np.hypot(dx, dy), 1e-3)
            pen = np.where(lane | free, 0, np.clip(r + GT - L, 0, 5))
            Q += np.stack([dx / L * pen, dy / L * pen], 1)
            for w, (i, t0, hold) in held.items():
                a = stop + min(1.0, (t - t0) / hold) * r * 0.7 / RL
                Q[ids == i] = (math.cos(a) * (RL + w * SIDE), math.sin(a) * (RL + w * SIDE))
            V = (Q - P) / dt
            sp = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-3)
            V *= (np.minimum(sp, 900) / sp)[:, None]
            P = Q
            rho, th = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
            along = (th - START) % (2 * np.pi)
            free &= (rho > RIN - 1) & (t - born < 0.3)
            # dans chaque file, la bille la plus avancée s'empale
            for w in (1.0, -1.0):
                if w not in held:
                    g = np.nonzero(lane & (side == w) & (along >= stop - START))[0]
                    if len(g):
                        g = g[np.argmax(along[g])]
                        queue = int((lane & (side == w) & (along > LANE - 0.5)).sum())
                        held[w] = (int(ids[g]), t, max(0.030, 0.20 - 0.022 * queue) if hits else 0.20)
                elif t - held[w][1] >= held[w][2]:
                    h = int(np.nonzero(ids == held[w][0])[0][0])
                    hits.append((t, P[h, 0], P[h, 1]))
                    e, tg = P[h] / np.hypot(*P[h]), np.array([-P[h, 1], P[h, 0]]) / np.hypot(*P[h])
                    kid = [P[h] - e * 5 - tg * r * 0.5, P[h] - e * 5 + tg * r * 0.5]
                    j = rng.uniform(-130, 130, 4)
                    vk = [-e * (620 + j[0]) - tg * (150 + j[1]), -e * (620 + j[2]) + tg * (330 + j[3])]
                    keep = np.arange(len(P)) != h
                    P, V = np.vstack([P[keep], kid]), np.vstack([V[keep], vk])
                    ids, born = np.r_[ids[keep], nid, nid + 1], np.r_[born[keep], t, t]
                    lane, free, side = np.r_[lane[keep], False, False], np.r_[free[keep], True, True], np.r_[side[keep], 0.0, 0.0]
                    along = np.r_[along[keep], 0.0, 0.0]
                    nid += 2
                    del held[w]
            press += (tot / len(P) - press) * dt * 1.5
        if full is None and press > PRESS:
            full = f + 1
    if log:
        tm = np.array([h[0] for h in hits])
        print(seed, "piquées toutes les 2 s :", [int((tm < x).sum()) for x in range(2, int(tm[-1]) + 3, 2)],
              "total", len(hits), "billes", len(P), f"pression {press:.2f}", f"{len(frames) / FPS:.2f} s", flush=True)
        print("   pression :", [round(pr[i], 2) for i in range(0, len(pr), 120)])
    return frames, np.array(hits), full


if __name__ == "__main__":
    import sys
    for s in map(int, sys.argv[1:] or ["0"]):
        simulate(s, log=True)
