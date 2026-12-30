"""
Simulation de ball_grinder.py (numpy seul).

Deux mâchoires (parts de cercle) tournent dans le même sens. L'une attend pendant que l'autre
fait le tour et vient la percuter ; puis les rôles s'inversent. Une bille pincée entre les deux
se casse en deux billes de la génération suivante. Rien n'est écrit d'avance : le nombre de
billes cassées à chaque choc, et donc la durée, viennent de la simulation.
"""
import math

import numpy as np

FPS, SUB = 60, 6
R = 430.0                        # rayon de l'arène
RB = 366.0                       # rayon des mâchoires : le couloir restant laisse fuir des billes
HALF = math.radians(25)          # demi-angle d'une mâchoire
LIMIT = 1000                     # au-delà, tout explose
N0 = 20
PUSH = 8.0                       # une bille prise dans une mâchoire en ressort en glissant (px par sous-pas)
PINCH = 0.35                     # ouverture (radians) sous laquelle rien ne ressort
RAD = np.array([27, 25, 22.5, 20, 17.8, 15.8, 13.9, 12.3, 11, 10, 9.3, 8.8, 8.4, 8.1, 7.8, 7.5, 7.3, 7.1, 7.0, 6.9])
SWEEP = 2 * math.pi - 4 * HALF   # chemin de la mâchoire mobile entre deux chocs
HOLD = 0.13                      # part du cycle où elles restent collées
U0 = 0.80                        # la vidéo commence là, dans l'élan du premier choc
START = -2.2                     # orientation de départ
CREEP, KICK = 0.22, 0.16         # avance lente commune, et recul après chaque choc


def period(k):
    """durée du cycle qui précède le choc k : 2,7 s au début, 2,1 s à la fin"""
    return max(2.1, 2.7 - 0.06 * k)


def ease(u):
    q = np.clip((u - HOLD) / (1 - HOLD), 0, 1)
    return 0.12 * q + 0.88 * q ** 2.6


def clap_time(k):
    return (1 - U0) * period(0) + sum(period(j) for j in range(1, k + 1))


def blades(t):
    """angles du milieu des deux mâchoires à l'instant t (croissants tous les deux)"""
    k, t1 = 0, clap_time(0)
    base = CREEP * t
    while t >= t1:
        base += KICK * (1 - math.exp(-(t - t1) / 0.10))
        k += 1
        t1 += period(k)
    u = 1 - (t1 - t) / period(k)
    # la mâchoire k % 2 est mobile ; à chaque choc elle a fait un balayage de plus que l'autre
    a0 = base + START + SWEEP * ((k + 1) // 2)
    a1 = base + START + SWEEP * (k // 2) + SWEEP + 2 * HALF
    if k % 2 == 0:
        a0 += SWEEP * float(ease(u))
    else:
        a1 += SWEEP * float(ease(u))
    return a0, a1, k, u


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def aperture(t):
    """ouverture (radians) entre la mâchoire mobile et celle qui attend"""
    _, _, k, u = blades(t)
    return SWEEP * (1 - float(ease(u))), k


def simulate(seed=0, max_t=60.0, log=False):
    rng = np.random.default_rng(seed)
    a0, a1, _, _ = blades(0.0)
    # billes blanches : dix devant la mâchoire qui arrive, les autres dans le reste de l'arène
    gap = wrap(a1 - a0) % (2 * np.pi)
    P = []
    while len(P) < N0:
        inside = len(P) < 10
        lo, hi = (a0 + HALF, a0 + gap - HALF) if inside else (a1 + HALF, a0 + 2 * np.pi - HALF)
        th, rh = rng.uniform(lo, hi), rng.uniform(70, RB - 45 if inside else R - 40)
        p = np.array([math.cos(th), math.sin(th)]) * rh
        ok = all(math.hypot(*(p - q)) > 2 * RAD[0] + 8 for q in P)
        for b in (a0, a1):
            d = abs(wrap(th - b)) - HALF
            ok = ok and (d > np.pi / 2 or rh * math.sin(max(d, 0)) > RAD[0] + 4)
        if ok:
            P.append(p)
    P = np.array(P)
    ang = rng.uniform(0, 2 * np.pi, N0)
    V = np.stack([np.cos(ang), np.sin(ang)], 1) * 170
    gen, ids, born = np.zeros(N0, int), np.arange(N0), np.full(N0, -9.0)
    nid, dt = N0, 1.0 / (FPS * SUB)
    frames, breaks, full = [], [], None
    for f in range(int(max_t * FPS)):
        frames.append((P.copy(), gen.copy(), ids.copy()))
        if full is not None and f - full >= 5:     # le temps que la dernière gerbe sorte
            break
        r = RAD[gen]
        d2 = ((P[:, None] - P[None]) ** 2).sum(2)
        ii, jj = np.nonzero(np.triu(d2 < (r[:, None] + r[None] + 26) ** 2, 1))
        for s in range(SUB):
            t = f / FPS + s * dt
            b0, b1, k, u = blades(t + dt)
            Q = P + V * dt
            r = RAD[gen]
            for _ in range(2):                     # contacts entre billes
                d = Q[jj] - Q[ii]
                L = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-3)
                pen = r[ii] + r[jj] - L
                m = pen > 0
                i, j = ii[m], jj[m]
                c = d[m] / L[m, None] * (np.minimum(pen[m], 5) * 0.42)[:, None]
                wi = (r[j] ** 2 / (r[i] ** 2 + r[j] ** 2))[:, None] * 2
                for ax in (0, 1):
                    Q[:, ax] -= np.bincount(i, c[:, ax] * wi[:, 0], len(Q))
                    Q[:, ax] += np.bincount(j, c[:, ax] * (2 - wi[:, 0]), len(Q))
            rho, th = np.hypot(Q[:, 0], Q[:, 1]), np.arctan2(Q[:, 1], Q[:, 0])
            fresh = (t - born) < 0.30
            free = ~(fresh & (rho < RB + r))       # une bille qui vient de naître sort sans être reprise
            touch = np.zeros((len(Q), 2), bool)
            for n, b in enumerate((b0, b1)):
                dl = wrap(th - b)
                side = np.where(dl >= 0, 1.0, -1.0)
                e = np.abs(dl) - HALF
                face = rho * np.sin(np.clip(e, -np.pi / 2, np.pi / 2))
                # une face (plane) jusqu'au rayon RB, puis le bord arrondi
                near = (e < np.pi / 2) & (rho * np.cos(np.clip(e, -np.pi, np.pi)) < RB) & (face < r)
                arc = (e < 0) & (rho > RB - 30) & (rho < RB + r)
                corner = ~near & ~arc & (e > 0) & (e < 0.6)
                near &= ~arc
                touch[:, n] = near & (face < r + 0.5)
                h = np.nonzero(near & free)[0]
                fa = b + side[h] * HALF
                nrm = np.stack([-np.sin(fa) * side[h], np.cos(fa) * side[h]], 1)
                Q[h] += nrm * np.minimum(r[h] - face[h], PUSH)[:, None]
                h = np.nonzero(arc & free)[0]
                Q[h] *= (1 + np.minimum(RB + r[h] - rho[h], PUSH) / rho[h])[:, None]
                fa = b + side * HALF
                cd = Q - np.stack([np.cos(fa), np.sin(fa)], 1) * RB
                cl = np.maximum(np.hypot(cd[:, 0], cd[:, 1]), 1e-3)
                h = np.nonzero(corner & free & (cl < r))[0]
                Q[h] += cd[h] * ((r[h] - cl[h]) / cl[h])[:, None]
            rho = np.hypot(Q[:, 0], Q[:, 1])       # paroi
            out = rho > R - r
            Q[out] *= ((R - r[out]) / rho[out])[:, None]
            V = (Q - P) / dt
            nr = Q / np.maximum(rho, 1)[:, None]
            vr = (V * nr).sum(1)
            V[out] -= nr[out] * (np.maximum(vr[out], 0) * 1.6 + 40)[:, None]
            sp = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-3)
            cruise = 170 + 40 * np.sqrt(gen)       # elles flottent toujours un peu, sans gravité
            tgt = np.where(sp > cruise, cruise + (np.minimum(sp, 1500) - cruise) * math.exp(-dt * 3.2), sp + (cruise - sp) * dt * 4)
            V *= (tgt / sp)[:, None]
            P = Q
            # billes pincées : au contact des deux mâchoires, ou encore dedans quand elles se ferment
            opening = SWEEP * (1 - float(ease(u)))
            if opening < 1.2 and opening > 0:
                mid = (b0 + HALF + opening / 2) if k % 2 == 0 else (b1 + HALF + opening / 2)
                rho, th = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
                dl = np.abs(wrap(th - mid))
                width = 2 * rho * math.sin(opening / 2)
                hit = ~fresh & (rho < RB) & (dl < opening / 2 + 0.12) & ((width < 2 * r) | (opening < PINCH))
                h = np.nonzero(hit)[0]
                if len(h):
                    for q in h:
                        breaks.append((t, P[q, 0], P[q, 1], gen[q], k))
                    n = len(h)
                    g2 = np.repeat(np.minimum(gen[h] + 1, len(RAD) - 1), 2)
                    sgn = np.tile([-1.0, 1.0], n)
                    spread = sgn * rng.uniform(0.05, 0.75, 2 * n)
                    v = rng.uniform(900, 1700, 2 * n)
                    ez = np.array([-math.sin(mid), math.cos(mid)])
                    pc = np.repeat(P[h], 2, 0) + ez * (sgn * RAD[g2] * 0.6)[:, None]
                    vc = np.stack([np.cos(mid + spread), np.sin(mid + spread)], 1) * v[:, None]
                    keep = ~hit
                    P, V = np.concatenate([P[keep], pc]), np.concatenate([V[keep], vc])
                    gen = np.concatenate([gen[keep], g2])
                    ids = np.concatenate([ids[keep], np.arange(nid, nid + 2 * n)])
                    born = np.concatenate([born[keep], np.full(2 * n, t)])
                    nid += 2 * n
                    r = RAD[gen]
                    d2 = ((P[:, None] - P[None]) ** 2).sum(2)
                    ii, jj = np.nonzero(np.triu(d2 < (r[:, None] + r[None] + 26) ** 2, 1))
        if full is None and len(P) >= LIMIT:
            full = f + 1
    if log:
        ks = np.array([b[4] for b in breaks])
        c = N0
        for k in range(ks.max() + 1):
            n = int((ks == k).sum())
            tb = [b[0] for b in breaks if b[4] == k]
            print(f"  choc {k:2d} à {clap_time(k):5.2f} s : {c:4d} -> {c + n:4d}  (x{(c + n) / c:.2f})"
                  + (f"  casse {min(tb):.2f}-{max(tb):.2f}" if tb else ""))
            c += n
        print("  générations :", np.bincount(gen).tolist(), "durée", len(frames) / FPS)
    return frames, np.array(breaks), full


if __name__ == "__main__":
    import sys, time
    for s in map(int, sys.argv[1:] or ["0"]):
        t0 = time.time()
        print("graine", s)
        simulate(s, log=True)
        print(f"  calcul {time.time() - t0:.0f} s")
