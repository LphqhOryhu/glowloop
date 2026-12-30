"""
Simulation de ball_grinder_v2.py (numpy seul).

Deux masses en parts de cercle, collées à la paroi, tournent dans le même sens. L'une rattrape
l'autre et la percute, une fois en haut, une fois en bas. Les billes prises entre elles se
cassent en deux billes de la génération suivante. Une partie des nouvelles billes reste derrière
la ligne de choc, à l'abri du choc suivant : le nombre de billes ne double donc pas à chaque fois.
"""
import math

import numpy as np

FPS, SUB = 60, 8
R = 450.0                        # rayon de l'arène, et des masses
HALF = math.radians(18)          # demi-angle d'une masse
WIDE = 2 * HALF
RAD = 8.2                        # toutes les billes ont la même taille
LIMIT = 2000                     # au-delà, tout explose
N0 = 46
KEEP = 0.80                      # part des nouvelles billes qui reste derrière la ligne de choc
SWEEP = 2 * math.pi - 2 * WIDE   # avance de la masse rapide sur la lente, entre deux chocs
HOLD = 0.10                      # part du cycle où elles restent collées
U0 = 0.80                        # la vidéo commence là, dans l'élan du premier choc
PUSH = 9.0                       # une bille prise dans une masse en ressort en glissant (px par sous-pas)


def period(k):
    return max(2.6, 3.0 - 0.04 * k)


def ease(u):
    q = np.clip((u - HOLD) / (1 - HOLD), 0, 1)
    return 0.25 * q + 0.75 * q ** 2.3


def clap_time(k):
    return (1 - U0) * period(0) + sum(period(j) for j in range(1, k + 1))


def clap_angle(k):
    """choc en haut (k pair), puis en bas (k impair)"""
    return -math.pi / 2 + math.pi * (k % 2)


def blades(t):
    """(milieu de la masse lente, milieu de la masse rapide, choc à venir, avancement du cycle)"""
    k, t1 = 0, clap_time(0)
    while t >= t1:
        k += 1
        t1 += period(k)
    u = 1 - (t1 - t) / period(k)
    line = clap_angle(k + 1) + (math.pi + WIDE) * u              # avant de la masse lente
    return line - HALF, line + SWEEP * float(ease(u)) + HALF, k, u


def aperture(t):
    return SWEEP * (1 - float(ease(blades(t)[3])))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate(seed=0, max_t=45.0, log=False):
    rng = np.random.default_rng(seed)
    r = RAD
    slow, fast, _, u = blades(0.0)
    op = SWEEP * (1 - float(ease(u)))
    P = []
    while len(P) < N0:                             # 27 billes devant la masse rapide, 19 derrière
        lo, w = (fast + HALF, op) if len(P) < 27 else (slow + HALF, SWEEP - op)
        q, rh = rng.uniform(0, w), R * math.sqrt(rng.uniform(0.05, 0.86))
        p = np.array([math.cos(lo + q), math.sin(lo + q)]) * rh
        if rh * math.sin(min(q, w - q, 1.5)) > r + 6 and all(math.hypot(*(p - o)) > 4 * r for o in P):
            P.append(p)
    P = np.array(P)
    a = rng.uniform(0, 2 * np.pi, N0)
    V = np.stack([np.cos(a), np.sin(a)], 1) * 200
    gen, ids, born, tag = np.zeros(N0, int), np.arange(N0), np.full(N0, -9.0), np.zeros(N0, bool)
    ride = tag.copy()
    nid, dt = N0, 1.0 / (FPS * SUB)
    frames, breaks, full = [], [], None

    def pairs(P):
        """paires de billes proches, par cases"""
        cell = 2 * r + 14
        cx, cy = ((P + R + 100) // cell).astype(int).T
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
        d = P[ii] - P[jj]
        m = (d * d).sum(1) < cell ** 2
        return ii[m], jj[m]

    for f in range(int(max_t * FPS)):
        frames.append((P.copy(), gen.copy(), ids.copy()))
        if full is not None and f - full >= 5:
            break
        ii, jj = pairs(P)
        for s in range(SUB):
            t = f / FPS + s * dt
            slow, fast, k, u = blades(t + dt)
            op = SWEEP * (1 - float(ease(u)))
            Q = P + V * dt
            w = (math.pi + WIDE) / period(k) * dt  # les billes restées sur la ligne de choc tournent avec elle
            on = ride & (t - born < 0.42)
            Q[on] += np.stack([-P[on, 1], P[on, 0]], 1) * w
            for _ in range(2):                     # contacts entre billes
                d = Q[jj] - Q[ii]
                L = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-3)
                pen = 2 * r - L
                m = pen > 0
                c = d[m] / L[m, None] * (np.minimum(pen[m], 5) * 0.42)[:, None]
                for ax in (0, 1):
                    Q[:, ax] += np.bincount(jj[m], c[:, ax], len(Q)) - np.bincount(ii[m], c[:, ax], len(Q))
            rho, th = np.hypot(Q[:, 0], Q[:, 1]), np.arctan2(Q[:, 1], Q[:, 0])
            fresh = (t - born) < np.where(tag, 0.42, 0.30)
            inside = np.zeros(len(Q), bool)
            for b, home in ((slow, 1.0), (fast, -1.0)):      # home : côté de la ligne du dernier choc
                dl = wrap(th - b)
                side = np.where(tag, home, np.where(dl >= 0, 1.0, -1.0))
                e = side * dl - HALF
                face = rho * np.sin(np.clip(e, -np.pi / 2, np.pi / 2))
                near = (np.abs(dl) < HALF + np.pi / 2) & (face < r) & (e < np.pi / 2) & (e > -WIDE - 0.02)
                inside |= near
                h = np.nonzero(near & ~fresh)[0]
                fa = b + side[h] * HALF
                Q[h] += np.stack([-np.sin(fa) * side[h], np.cos(fa) * side[h]], 1) * np.minimum(r - face[h], PUSH)[:, None]
            h = np.nonzero(on)[0]                  # elles ne débordent pas des deux masses
            mid = (slow + fast) / 2
            dl = wrap(np.arctan2(Q[h, 1], Q[h, 0]) - mid)
            lim = (wrap(fast - slow) % (2 * math.pi)) / 2 + HALF * 0.55
            q, a = np.hypot(Q[h, 0], Q[h, 1]), mid + np.clip(dl, -lim, lim)
            far = np.abs(dl) > lim
            Q[h[far]] = np.stack([np.cos(a) * q, np.sin(a) * q], 1)[far]
            tag &= fresh | inside
            rho = np.hypot(Q[:, 0], Q[:, 1])       # paroi
            out = rho > R - r
            Q[out] *= ((R - r) / rho[out])[:, None]
            V = (Q - P) / dt
            V[on] -= np.stack([-P[on, 1], P[on, 0]], 1) * w / dt
            nr = Q / np.maximum(rho, 1)[:, None]
            vr = (V * nr).sum(1)
            V[out] -= nr[out] * (np.maximum(vr[out], 0) * 1.6 + 40)[:, None]
            sp = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-3)
            V *= (np.where(sp > 200, 200 + (np.minimum(sp, 1500) - 200) * math.exp(-dt * 3.2), sp + (200 - sp) * dt * 4) / sp)[:, None]
            P = Q
            # billes cassées : coincées entre les deux faces, ou en trop quand il n'y a plus de place
            if op > 1.6:
                continue
            rho, th = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
            pos = wrap(th - (fast + HALF + op / 2)) + op / 2       # angle depuis la face de la masse rapide
            room = ~fresh & (pos > -0.12) & (pos < op + 0.12)
            hit = room & ((2 * rho * math.sin(op / 2) < 2 * r) | (op < 0.10))
            extra = int((room & ~hit).sum() - 0.92 * 0.5 * R * R * op / (math.pi * r * r))
            if extra > 0:
                c = np.nonzero(room & ~hit)[0]
                hit[c[np.argsort(pos[c])[:extra]]] = True
            h = np.nonzero(hit)[0]
            if not len(h):
                continue
            n = len(h)
            for q in h:
                breaks.append((t, P[q, 0], P[q, 1], gen[q], k))
            final = op < 0.35
            stay = rng.random(2 * n) < KEEP
            sgn = np.where(stay, 0.0, rng.choice([-1.0, 1.0], 2 * n)) if final else np.full(2 * n, -1.0)
            if not final:
                stay[:] = True
            th2 = np.repeat(th[h], 2)
            er, et = np.stack([np.cos(th2), np.sin(th2)], 1), np.stack([-np.sin(th2), np.cos(th2)], 1)
            jit = rng.uniform(-1, 1, 2 * n)
            vc = er * (rng.uniform(-420, 420, 2 * n))[:, None] + et * (sgn * rng.uniform(900, 1500, 2 * n) + jit * 260)[:, None]
            pc = np.repeat(P[h], 2, 0) + et * (np.tile([-1.0, 1.0], n) * r * 0.6)[:, None]
            keep = ~hit
            P, V = np.concatenate([P[keep], pc]), np.concatenate([V[keep], vc])
            gen = np.concatenate([gen[keep], np.repeat(gen[h] + 1, 2)])
            ids = np.concatenate([ids[keep], np.arange(nid, nid + 2 * n)])
            born = np.concatenate([born[keep], np.full(2 * n, t)])
            # une bille cassée avant le choc sort derrière la masse rapide (déjà le bon côté)
            tag = np.concatenate([tag[keep], stay])
            ride = np.concatenate([ride[keep], stay & final])
            nid += 2 * n
            ii, jj = pairs(P)
        if full is None and len(P) >= LIMIT:
            full = f + 1
    if log:
        ks = np.array([b[4] for b in breaks])
        c, seq = N0, []
        for k in range(int(ks.max()) + 1):
            c += int((ks == k).sum())
            tb = [b[0] for b in breaks if b[4] == k]
            seq.append(f"{c}({clap_time(k) - min(tb):.2f})" if tb else str(c))
        print(seed, " ".join(seq), "gen", np.bincount(gen).tolist(), f"{len(frames) / FPS:.2f} s", flush=True)
    return frames, np.array(breaks), full


if __name__ == "__main__":
    import sys
    for s in map(int, sys.argv[1:] or ["0"]):
        simulate(s, log=True)
