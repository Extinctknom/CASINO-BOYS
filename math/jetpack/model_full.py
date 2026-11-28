"""
Jetpack runner - full obstacle set verification.

Original obstacle designs covering the standard jetpack-runner hazard kinds:
  0 GATE      barrier with an opening (opening drifts between gates; tight w.p. THETA)
  1 BAR       solid barrier segment at some height, a few frames thick
  2 DIAGONAL  slanted barrier: a band that shifts up/down while it passes
  3 SPINNER   rotating barrier: its vertical extent changes frame to frame
  4 BEAM      screen-wide beam: warns, then is live for several frames
  5 ROCKET    homing rocket: tracks you during warning, LOCKS onto your height,
              hits HOMING_DELAY frames later (dodge by moving > radius)
  6 VOLLEY    several rockets at fixed, pre-warned heights arriving together

Physics: 16 frames per second, strip = 3 s = 48 frames.  State (height y, speed v);
each frame thrust (v+1) or fall (v-1), |v| <= VMAX, floor/ceiling stop you.

Exact solver: dynamic programming over every reachable (y, v) state, frame by
frame, with the rocket lock height added to the state while a homing rocket is
in flight.

  IMPOSSIBLE: no input sequence survives the nominal hazards
  FAIR:       survivable with every hazard 1 cell bigger (no pixel-perfect play)
              AND trap-free: with the screen showing LOOKAHEAD frames ahead, no
              state that looks safe on screen is a dead end
  ambiguous:  neither -> never shown
Near-miss margin: smallest k such that shrinking every hazard by k cells makes
the impossible strip survivable ("the hazards were k cells too big").
"""
import numpy as np

Y, VMAX = 48, 2
NV = 2 * VMAX + 1
FPS = 16
T = 48                         # frames per strip (3 s)
LOOKAHEAD = 24                 # frames visible ahead (1.5 s of screen)
EV_GAP = (6, 10)               # frames between obstacle groups
THETA = 0.5
J = 22
W_NORM, W_TIGHT = 12, 6
ROCKET_R, HOMING_DELAY = 2, 6
NAMES = ["gate", "bar", "diagonal", "spinner", "beam", "rocket", "volley"]
TYPE_P = np.array([0.36, 0.12, 0.10, 0.10, 0.12, 0.12, 0.08])

SECTION_M = 250
K_MAX = 50
q = np.array([0.0] + [min(0.003 * k, 0.08) for k in range(1, K_MAX + 1)])
M = 1.0 / np.cumprod(1.0 - q)
RNG = np.random.default_rng(42)
ROWS = np.arange(Y)


# ---------------------------------------------------------------- generator
def band(lo, hi):
    return (ROWS[None, :] >= lo[:, None]) & (ROWS[None, :] <= hi[:, None])


def generate(n):
    """F[i,t,y]: hazard rows per frame. rockets: list of (sel, t_lock, t_hit) per slot.
    tag[i,t,type]: which hazard types are live at frame t (for cause attribution)."""
    F = np.zeros((n, T + 1, Y), dtype=bool)
    tag = np.zeros((n, T + 1, len(NAMES)), dtype=bool)
    counts = np.zeros((n, len(NAMES)), dtype=np.int64)
    tight_n = np.zeros(n, dtype=np.int64)
    rock_lock = np.full((n, 8), -1)
    rock_hit = np.full((n, 8), -1)
    t = RNG.integers(2, 6, size=n)
    gate_c = RNG.integers(0, Y, size=n)
    prev_rocket = np.zeros(n, dtype=bool)
    for s in range(8):
        z = RNG.choice(len(NAMES), size=n, p=TYPE_P)
        z = np.where(prev_rocket & (z == 5), 0, z)            # no back-to-back homing rockets
        dur = np.choose(z, [2, 3, 4, 4, 6, 1, 1])
        lead = np.where((z == 5) | (z == 6), HOMING_DELAY, 0)  # rockets arrive after warning
        ok = t + lead + dur - 1 <= T
        for ty in range(len(NAMES)):
            sel = ok & (z == ty)
            idx = np.where(sel)[0]
            if len(idx) == 0:
                continue
            counts[idx, ty] += 1
            t0 = t[idx]
            if ty == 0:
                tight = RNG.random(len(idx)) < THETA
                tight_n[idx] += tight
                w = np.where(tight, W_TIGHT, W_NORM)
                c = gate_c[idx] + RNG.integers(-J, J + 1, size=len(idx))
                half = w // 2
                c = np.clip(c, half, Y - 1 - (w - 1 - half))
                gate_c[idx] = c
                mask = ~band(c - half, c - half + w - 1)
                for d in range(2):
                    F[idx, t0 + d] |= mask
                    tag[idx, t0 + d, ty] = True
            elif ty == 1:
                L = RNG.integers(10, 21, size=len(idx))
                lo = RNG.integers(0, Y - L + 1)
                for d in range(3):
                    F[idx, t0 + d] |= band(lo, lo + L - 1)
                    tag[idx, t0 + d, ty] = True
            elif ty == 2:
                L = 12
                lo = RNG.integers(4, Y - L - 4, size=len(idx))
                sl = RNG.choice([-2, 2], size=len(idx))
                for d in range(4):
                    a = np.clip(lo + sl * d, 0, Y - L)
                    F[idx, t0 + d] |= band(a, a + L - 1)
                    tag[idx, t0 + d, ty] = True
            elif ty == 3:
                c = RNG.integers(10, Y - 10, size=len(idx))
                phi = RNG.random(len(idx)) * np.pi
                om = RNG.choice([-1, 1], size=len(idx)) * np.pi / 6
                for d in range(4):
                    h = np.maximum(1, np.round(10 * np.abs(np.sin(phi + om * d)))).astype(int)
                    F[idx, t0 + d] |= band(c - h, c + h)
                    tag[idx, t0 + d, ty] = True
            elif ty == 4:
                r = RNG.integers(2, Y - 2, size=len(idx))
                for d in range(6):
                    F[idx, t0 + d] |= band(r - 2, r + 1)
                    tag[idx, t0 + d, ty] = True
            elif ty == 5:
                rock_lock[idx, s] = t0
                rock_hit[idx, s] = t0 + HOMING_DELAY
                tag[idx, t0 + HOMING_DELAY, ty] = True
            elif ty == 6:
                th = t0 + HOMING_DELAY
                for _ in range(3):
                    r = RNG.integers(0, Y, size=len(idx))
                    F[idx, th] |= band(r - ROCKET_R, r + ROCKET_R)
                tag[idx, th, ty] = True
        prev_rocket = ok & (z == 5)
        gap = RNG.integers(EV_GAP[0], EV_GAP[1] + 1, size=n)
        t = np.where(ok, t + np.maximum(gap, np.where((z == 5) | (z == 6), HOMING_DELAY + 1, 0)), t)
    return dict(F=F, lock=rock_lock, hit=rock_hit, tag=tag, counts=counts, tight=tight_n)


def adjust(F, k):
    """k>0: grow hazards by k cells (slack test). k<0: shrink by |k| (near-miss test)."""
    if k == 0:
        return F
    G = F.copy()
    if k > 0:
        for d in range(1, k + 1):
            G[..., d:] |= F[..., :-d]
            G[..., :-d] |= F[..., d:]
    else:
        for d in range(1, -k + 1):
            up = np.ones_like(F); up[..., :-d] = F[..., d:]
            dn = np.ones_like(F); dn[..., d:] = F[..., :-d]
            G &= up & dn
    return G


# ------------------------------------------------------------- transitions
MOVES = [(vi, max(-VMAX, min(VMAX, vi - VMAX + a))) for vi in range(NV) for a in (1, -1)]


def fwd(R):
    N = np.zeros_like(R)
    for vi, v2 in MOVES:
        src = R[:, :, vi]
        j = v2 + VMAX
        if v2 > 0:
            N[:, v2:, j] |= src[:, :Y - v2]
            N[:, Y - 1, VMAX] |= src[:, Y - v2:].any(1)
        elif v2 < 0:
            m = -v2
            N[:, :Y - m, j] |= src[:, m:]
            N[:, 0, VMAX] |= src[:, :m].any(1)
        else:
            N[:, :, j] |= src
    return N


def bwd(C):
    P = np.zeros_like(C)
    for vi, v2 in MOVES:
        j = v2 + VMAX
        if v2 > 0:
            P[:, :Y - v2, vi] |= C[:, v2:, j]
            P[:, Y - v2:, vi] |= C[:, Y - 1, VMAX][:, None]
        elif v2 < 0:
            m = -v2
            P[:, m:, vi] |= C[:, :Y - m, j]
            P[:, :m, vi] |= C[:, 0, VMAX][:, None]
        else:
            P[:, :, vi] |= C[:, :, j]
    return P


def aug_step(A, step):
    """Apply step to augmented sets A[(i), y, v, ylock] by folding ylock into batch."""
    n = A.shape[0]
    B = A.transpose(0, 3, 1, 2).reshape(n * Y, Y, NV)
    return step(B).reshape(n, Y, Y, NV).transpose(0, 2, 3, 1)


def dodge_ok(r):
    """mask[y, ylock]: True if |y - ylock| > r (rocket misses)."""
    return np.abs(ROWS[:, None] - ROWS[None, :]) > r


def start_set(n):
    S = np.zeros((n, Y, NV), dtype=bool)
    S[:, :, VMAX - 1:VMAX + 2] = True
    return S


# ------------------------------------------------------------------ passes
def forward(sec, F, r, record=False):
    """Returns final reachable set; optionally per-frame reachable sets."""
    n = F.shape[0]
    R = start_set(n)
    lock, hit = sec["lock"], sec["hit"]
    aug_idx = np.zeros(0, dtype=int)
    A = np.zeros((0, Y, NV, Y), dtype=bool)
    A_hit = np.zeros(0, dtype=int)
    rec = [R.copy()] if record else None
    dmask = dodge_ok(r)
    for t in range(1, T + 1):
        R = fwd(R) & ~F[:, t, :, None]
        if len(aug_idx):
            A = aug_step(A, fwd) & ~F[aug_idx, t, :, None, None]
            done = A_hit == t
            if done.any():
                Ad = A[done] & dmask[None, :, None, :]
                R[aug_idx[done]] = Ad.any(3)
                aug_idx, A, A_hit = aug_idx[~done], A[~done], A_hit[~done]
            if len(aug_idx):
                R[aug_idx] = False      # placeholder; true set lives in A
        starts = np.where((lock == t).any(1))[0]
        if len(starts):
            th = np.where(lock[starts] == t, hit[starts], -1).max(1)
            newA = R[starts][:, :, :, None] & np.eye(Y, dtype=bool)[:, None, :]
            aug_idx = np.concatenate([aug_idx, starts])
            A = np.concatenate([A, newA])
            A_hit = np.concatenate([A_hit, th])
            R[starts] = False
        if record:
            Rv = R.copy()
            if len(aug_idx):
                Rv[aug_idx] = A.any(3)
            rec.append(Rv)
    return R, rec


def backward(sec, F, r, t_end, t_start, C_end=None):
    """Co-reachable sets: states at frame t from which frames t+1..t_end survive.
    Returns dict t -> set for every t in [t_start, t_end] outside rocket flights."""
    n = F.shape[0]
    C = np.ones((n, Y, NV), dtype=bool) if C_end is None else C_end.copy()
    C &= ~F[:, t_end, :, None]
    lock, hit = sec["lock"], sec["hit"]
    out = {t_end: C.copy()}
    aug_idx = np.zeros(0, dtype=int)
    A = np.zeros((0, Y, NV, Y), dtype=bool)
    A_lock = np.zeros(0, dtype=int)
    dmask = dodge_ok(r)
    # rockets whose hit frame is t_end
    def start_aug(t, C):
        nonlocal aug_idx, A, A_lock
        s = np.where((hit == t).any(1))[0]
        s = s[np.where(hit[s] == t, lock[s], 10 ** 6).min(1) >= t_start]
        if len(s):
            tl = np.where(hit[s] == t, lock[s], -1).max(1)
            newA = C[s][:, :, :, None] & dmask[None, :, None, :]
            aug_idx = np.concatenate([aug_idx, s]); A = np.concatenate([A, newA])
            A_lock = np.concatenate([A_lock, tl]); C[s] = False
    start_aug(t_end, C)
    for t in range(t_end - 1, t_start - 1, -1):
        C = bwd(C) & ~F[:, t, :, None]
        if len(aug_idx):
            A = aug_step(A, bwd) & ~F[aug_idx, t, :, None, None]
            done = A_lock == t
            if done.any():
                diag = A[done][:, ROWS, :, ROWS].transpose(1, 0, 2)   # ylock == y
                C[aug_idx[done]] = diag
                aug_idx, A, A_lock = aug_idx[~done], A[~done], A_lock[~done]
        start_aug(t, C)
        out[t] = C.copy()
    return out


def in_flight(sec, t):
    return ((sec["lock"] >= 0) & (sec["lock"] <= t) & (sec["hit"] >= t)).any(1)


# --------------------------------------------------------------- classifier
def classify(sec):
    F = sec["F"]
    n = F.shape[0]
    Rn, recn = forward(sec, F, ROCKET_R, record=True)
    impossible = ~Rn.any((1, 2))
    Fs = adjust(F, 1)
    Rs, recs = forward(sec, Fs, ROCKET_R + 1, record=True)
    survivable = Rs.any((1, 2))
    co = backward(sec, Fs, ROCKET_R + 1, T, 0)
    trap = np.zeros(n, dtype=bool)
    for t in range(4, T - 4, 4):
        safe = backward(sec, Fs, ROCKET_R + 1, min(T, t + LOOKAHEAD), t)[t]
        ok = ~in_flight(sec, t)
        trap |= ok & (recs[t] & safe & ~co[t]).any((1, 2))
    fair = survivable & ~trap & ~impossible
    # near-miss margin and cause for impossible strips
    margin = np.full(n, -1)
    todo = impossible.copy()
    for k in range(1, 9):
        if not todo.any():
            break
        idx = np.where(todo)[0]
        sub = {kk: v[idx] for kk, v in sec.items()}
        Rk, _ = forward(sub, adjust(F[idx], -k), ROCKET_R - k)
        ok = Rk.any((1, 2))
        margin[idx[ok]] = k
        todo[idx[ok]] = False
    margin[todo] = 99
    cause = np.zeros((n, len(NAMES)), dtype=bool)
    alive = np.ones(n, dtype=bool)
    for t in range(1, T + 1):
        died = alive & ~recn[t].any((1, 2)) & impossible
        cause[died] = sec["tag"][died, t]
        alive &= ~died
    return impossible, fair, margin, cause


def sample(n_target, want_imp, batch=6000):
    out = {"margin": [], "cause": [], "counts": [], "tight": []}
    got, raw = 0, np.zeros(3)
    while got < n_target:
        sec = generate(batch)
        imp, fair, m, c = classify(sec)
        raw += [imp.sum(), fair.sum(), (~imp & ~fair).sum()]
        sel = imp if want_imp else fair
        out["margin"].append(m[sel]); out["cause"].append(c[sel])
        out["counts"].append(sec["counts"][sel]); out["tight"].append(sec["tight"][sel])
        got += sel.sum()
    return {k: np.concatenate(v)[:n_target] for k, v in out.items()}, raw


# --------------------------------------------------------------------- main
def main():
    print("=" * 72)
    sec = generate(6000)
    imp, fair, m, c = classify(sec)
    print("1. GENERATOR (raw strips)")
    print(f"   impossible {imp.mean():.2%}  fair {fair.mean():.2%}  ambiguous/never shown {(~imp & ~fair).mean():.2%}")
    print("   obstacles per strip: " + ", ".join(f"{NAMES[i]} {sec['counts'][:, i].mean():.2f}" for i in range(len(NAMES))))
    gate_open = ~(sec["F"].all(2)).any()
    print(f"   any frame fully blocked top-to-bottom: {'NO' if gate_open else 'YES'}")

    I, raw = sample(1500, True)
    Fr, _ = sample(3000, False)
    print("\n2. NEAR MISSES on impossible strips (hazards were k cells too big)")
    mm = I["margin"]
    for a, b, lab in [(1, 1, "1 cell"), (2, 2, "2 cells"), (3, 4, "3-4 cells"), (5, 99, "5+ cells")]:
        print(f"   {lab:9s}: {np.mean((mm >= a) & (mm <= b)):6.2%}")
    print("   what was on screen at the moment of death (can be several):")
    for i, nm in enumerate(NAMES):
        print(f"     {nm:9s} {I['cause'][:, i].mean():6.2%}")

    print("\n3. LOOK: average obstacles per strip, fair vs impossible")
    for i, nm in enumerate(NAMES):
        print(f"   {nm:9s} fair {Fr['counts'][:, i].mean():.2f}   impossible {I['counts'][:, i].mean():.2f}")
    print(f"   tight gates fair {Fr['tight'].mean():.2f}   impossible {I['tight'].mean():.2f}")

    print("\n4. ZERO EDGE (perfect player, construction B)")
    n = 200_000
    alive = np.ones(n, dtype=bool)
    for k in range(1, K_MAX + 1):
        alive &= RNG.random(n) >= q[k]
        if k in (1, 4, 12, 20, 30, 50):
            se = np.sqrt(M[k] - 1) / np.sqrt(n)
            print(f"   strip {k:2d} ({k*3:3d} s): payout {M[k]:6.2f}x  RTP {alive.mean()*M[k]:.4f}  (1 +/- {2*se:.4f})")


if __name__ == "__main__":
    main()
