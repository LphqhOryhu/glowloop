"""
Simulation de bille_pique_v2.py (numpy seul).

Une barre tourne dans une arène ronde, du centre à la paroi, et pousse les billes. La paroi s'ouvre sur un
couloir étroit qui passe à l'extérieur et les emmène, une par une, jusqu'à un pique. Chaque bille piquée se casse en deux, et les deux
repartent dans l'arène. Quand les billes sont trop serrées, l'arène cède : c'est la simulation qui décide quand.
"""
import math

import numpy as np

FPS, SUB = 60, 8
R = 450.0                        # paroi extérieure du couloir
RAD = 18.0                       # toutes les billes ont la même taille
RL = R - 5 - RAD - 3             # milieu du couloir
RG = RL - RAD - 7                # paroi de l'arène, que la barre frôle
GT = 4.0                         # demi-épaisseur du rail
RIN = RG - GT - RAD              # une bille de l'arène ne va pas plus loin
TIP = math.radians(-91)          # pointe du pique (le couloir tourne dans le sens des aiguilles d'une montre)
SPIKE = math.radians(13)         # longueur du pique
END = TIP + SPIKE + math.radians(5)      # fin du bloc qui porte le pique
LANE = math.radians(150)         # longueur du couloir
START = TIP - LANE
GAP = math.radians(36)           # la paroi s'écarte en douceur avant l'entrée du couloir
NB, OMEGA, BW = 1, 1.7, 14.0     # une seule barre, du centre au bord : nombre, vitesse (rad/s), demi-épaisseur
BR = RG - GT - BW                # bout de l'axe d'une barre
HUB = 34.0
BELT = 860.0                     # vitesse du tapis (px/s)
N_FREE, N_LANE = 72, 9
PRESS = 1.0                      # pression moyenne (px de chevauchement par bille) qui fait céder l'arène


def bar_angle(t):
    return OMEGA * t + 0.35


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate(seed=0, max_t=45.0, log=False):
    rng = np.random.default_rng(seed)
    r = RAD
    stop = TIP - (r * 0.55) / RL                   # angle où la bille s'empale
    P, lane = [], []
    for j in range(N_LANE):                        # le couloir est déjà plein : la première touche tout de suite
        a = stop - (0.12 * BELT + 42 * j * (1 + 0.12 * j)) / RL
        P.append((math.cos(a) * RL, math.sin(a) * RL))
        lane.append(True)
    while len(P) < N_LANE + N_FREE:
        a, q = rng.uniform(-math.pi, math.pi), rng.uniform(110, RIN - 20)
        p = np.array([math.cos(a), math.sin(a)]) * q
        d = wrap(a - bar_angle(0) - np.arange(NB) * 2 * math.pi / NB)
        if np.abs(d).min() * q > r + BW + 6 and all(math.dist(p, o) > 2.15 * r for o in P):
            P.append(tuple(p))
            lane.append(False)
    P, lane = np.array(P), np.array(lane)
    n0 = len(P)
    V = np.zeros((n0, 2))
    ids, born, free = np.arange(n0), np.full(n0, -9.0), np.zeros(n0, bool)
    held, t_held, hold = -1, 0.0, 0.0              # bille empalée
    nid, dt, press = n0, 1.0 / (FPS * SUB), 0.0
    frames, hits, pr, full = [], [], [], None

    for f in range(int(max_t * FPS)):
        cr = np.zeros(len(P), np.float32)          # avancement des craquelures
        if held >= 0:
            cr[ids == held] = min(1.0, (f / FPS - t_held) / hold)
        frames.append((P.copy(), ids.copy(), cr))
        pr.append(press)
        if full is not None and f - full >= 5:
            break
        for s in range(SUB):
            t = f / FPS + s * dt
            if s % 4 == 0 or len(P) != len(near):
                d2 = ((P[:, None] - P[None]) ** 2).sum(2)
                near = np.zeros(len(P))
                ii, jj = np.nonzero(np.triu(d2 < (2 * r + 16) ** 2, 1))
            rho = np.maximum(np.hypot(P[:, 0], P[:, 1]), 1e-3)
            er = P / rho[:, None]
            et = np.stack([-er[:, 1], er[:, 0]], 1)
            lane0 = lane & ~free
            along = (np.arctan2(P[:, 1], P[:, 0]) - START) % (2 * np.pi)
            belt = lane0 | ((rho > RIN - 5) & ~free & (along > END - START))
            # le sol freine, les barres entraînent un peu, la rotation chasse vers la paroi
            want = et * (0.45 * OMEGA * rho)[:, None] + er * 130
            want[belt] = et[belt] * BELT + er[belt] * 60
            door = ~lane & ~free & (along > 2 * np.pi - GAP) & (rho > RIN - 3 * r)
            want[door] = et[door] * BELT * 0.9 + er[door] * 420      # aspirées vers le couloir
            V += (want - V) * (dt * np.where(belt | door, 30.0, np.where(t - born < 0.35, 1.5, 3.0)))[:, None]
            Q = P + V * dt
            h = np.nonzero(ids == held)[0]
            tot = 0.0
            for it in range(3):                    # contacts entre billes
                d = Q[jj] - Q[ii]
                L = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-3)
                pen = 2 * r - L
                m = pen > 0
                c = d[m] / L[m, None] * (np.minimum(pen[m], 6) * 0.42)[:, None]
                for ax in (0, 1):
                    Q[:, ax] += np.bincount(jj[m], c[:, ax], len(Q)) - np.bincount(ii[m], c[:, ax], len(Q))
                tot = float(np.maximum(pen, 0).sum())
                # barres
                th0 = bar_angle(t + dt)
                for b in range(NB):
                    a = th0 + b * 2 * math.pi / NB
                    ux, uy = math.cos(a), math.sin(a)
                    s0 = np.clip(Q[:, 0] * ux + Q[:, 1] * uy, 0, BR)
                    dx, dy = Q[:, 0] - s0 * ux, Q[:, 1] - s0 * uy
                    L = np.maximum(np.hypot(dx, dy), 1e-3)
                    pen = np.clip(r + BW - L, 0, 7)
                    pen[lane0 | (rho > RG)] = 0
                    Q[:, 0] += dx / L * pen
                    Q[:, 1] += dy / L * pen
                # moyeu, rail, paroi
                rho = np.maximum(np.hypot(Q[:, 0], Q[:, 1]), 1e-3)
                th = np.arctan2(Q[:, 1], Q[:, 0])
                along = (th - START) % (2 * np.pi)
                if it == 0:
                    lane |= ~free & (rho > RG) & (along < LANE * 0.5)
                g = np.clip((along - 2 * np.pi + GAP) / GAP, 0, 1)
                lim = np.where(lane, RL, RIN + (RL - RIN) * g * g * (3 - 2 * g))
                out = RIN + (RL - RIN) * np.clip(1 - (t - born) / 0.07, 0, 1)      # les nouvelles billes rentrent vite
                lim = np.where(free, np.maximum(lim, out), lim)
                new = np.clip(rho, HUB + r, lim)
                new = np.where((rho > lim) & (rho - lim > 6), rho - 6, new)      # on y revient en douceur
                new = np.where(lane, np.clip(rho, RL - 2, RL + 2), new)
                Q *= (new / rho)[:, None]
            # entrée du couloir : le bout du rail trie les billes
            tx, ty = RG * math.cos(START), RG * math.sin(START)
            dx, dy = Q[:, 0] - tx, Q[:, 1] - ty
            L = np.maximum(np.hypot(dx, dy), 1e-3)
            pen = np.where(lane | free, 0, np.clip(r + GT - L, 0, 5))
            Q += np.stack([dx / L * pen, dy / L * pen], 1)
            if len(h):
                a = stop + min(1.0, (t - t_held) / hold) * r * 0.5 / RL
                Q[h] = (math.cos(a) * RL, math.sin(a) * RL)
            V = (Q - P) / dt
            sp = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-3)
            V *= (np.minimum(sp, 900) / sp)[:, None]
            P = Q
            rho, th = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
            along = (th - START) % (2 * np.pi)
            free &= (rho > RIN - 1) & (t - born < 0.3)
            # la bille la plus avancée du couloir s'empale
            if held < 0:
                g = np.nonzero(lane & (along >= stop - START))[0]
                if len(g):
                    g = g[np.argmax(along[g])]
                    held, t_held = int(ids[g]), t
                    queue = int((lane & (along > LANE - 0.75)).sum())
                    hold = max(0.035, 0.20 - 0.022 * queue) if hits else 0.20
            elif t - t_held >= hold:
                h = int(np.nonzero(ids == held)[0][0])
                hits.append((t, P[h, 0], P[h, 1]))
                e, tg = P[h] / rho[h], np.array([-P[h, 1], P[h, 0]]) / rho[h]
                kid = [P[h] - e * 6 - tg * 9, P[h] - e * 6 + tg * 9]
                j = rng.uniform(-90, 90, 4)
                vk = [-e * (620 + j[0]) - tg * (150 + j[1]), -e * (620 + j[2]) + tg * (330 + j[3])]
                keep = np.arange(len(P)) != h
                P, V = np.vstack([P[keep], kid]), np.vstack([V[keep], vk])
                ids, born = np.r_[ids[keep], nid, nid + 1], np.r_[born[keep], t, t]
                lane, free = np.r_[lane[keep], False, False], np.r_[free[keep], True, True]
                nid, held = nid + 2, -1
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
