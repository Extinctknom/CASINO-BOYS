"""
Jetpack runner – definitive verification model.

Physics (inertia, like a real jetpack runner):
  - screen is Y cells tall; state = (height y, vertical speed v), |v| <= VMAX
  - each frame the player either thrusts (v += 1) or falls (v -= 1); y += v
  - floor / ceiling stop the player (v -> 0)
  - a section is G zapper gates; gate g is D_g frames after the previous one
  - every gate has an opening (no gate is ever a closed wall); opening centre
    random-walks between gates, width W_NORM, or W_TIGHT with prob THETA

Classification of a generated section (exact, by dynamic programming over
every reachable (y, v) state):
  IMPOSSIBLE : no input sequence survives, even with full openings
  FAIR       : survivable with every opening shrunk by SLACK cells per side
               (no pixel-perfect play needed) AND trap-free: a player who sees
               the current and next gate can never steer into a dead end
  ambiguous  : neither -> the generator never shows it

The game = this generator restricted to FAIR U IMPOSSIBLE.  Section k shows an
IMPOSSIBLE section with probability q(k), else a FAIR one (construction B; by
Theorem 3 this is the generator's own distribution with the rate fixed exactly).
"""
import numpy as np

# ------------------------------------------------------------------ physics
Y, VMAX = 48, 2
NV = 2 * VMAX + 1
G = 6
D_MIN, D_MAX = 6, 10
J = 20                       # max change of opening centre between gates
W_NORM, W_TIGHT = 12, 6
SLACK = 1
THETA = 0.35                 # constant visible difficulty for the whole run
START_SPEEDS = (-1, 0, 1)    # after the obstacle-free lead-in

# ------------------------------------------------------------------ economy
SECTION_M = 250
K_MAX = 50
Q_STEP, Q_MAX = 0.003, 0.08
q = np.array([0.0] + [min(Q_STEP * k, Q_MAX) for k in range(1, K_MAX + 1)])
M = 1.0 / np.cumprod(1.0 - q)

RNG = np.random.default_rng(2026)


# ---------------------------------------------------------------- generator
def generate(n):
    """Raw sections: opening lo/hi rows per gate and frame gaps D."""
    tight = RNG.random((n, G)) < THETA
    w = np.where(tight, W_TIGHT, W_NORM)
    c = np.empty((n, G), dtype=np.int64)
    c[:, 0] = RNG.integers(0, Y, size=n)
    step = RNG.integers(-J, J + 1, size=(n, G))
    for g in range(1, G):
        c[:, g] = c[:, g - 1] + step[:, g]
    half = w // 2
    c = np.clip(c, half, Y - 1 - (w - 1 - half))
    lo = c - half
    hi = lo + w - 1
    D = RNG.integers(D_MIN, D_MAX + 1, size=(n, G))
    return dict(lo=lo, hi=hi, D=D, tight=tight)


def gate_mask(lo, hi, shrink=0):
    rows = np.arange(Y)
    m = (rows >= (lo + shrink)[:, None]) & (rows <= (hi - shrink)[:, None])
    return m[:, :, None]                       # (n, Y, 1) broadcast over v


# ------------------------------------------------------------- transitions
def _moves():
    out = []
    for vi in range(NV):
        for a in (1, -1):
            out.append((vi, max(-VMAX, min(VMAX, vi - VMAX + a))))
    return out


MOVES = _moves()


def fwd(R):
    """One frame forward: set of states reachable from R."""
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
    """One frame backward: states from which SOME input lands in C."""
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


def run_frames(S, D, step):
    """Apply `step` D[i] times to row i (vectorised, rows freeze when done)."""
    out = S.copy()
    for t in range(1, D.max() + 1):
        nxt = step(out)
        live = (D >= t)[:, None, None]
        out = np.where(live, nxt, out)
    return out


def start_set(n):
    S = np.zeros((n, Y, NV), dtype=bool)
    for v in START_SPEEDS:
        S[:, :, v + VMAX] = True
    return S


# ------------------------------------------------------------- classifier
def forward_pass(sec, shrink):
    """Reachable in-opening states at every gate; plus pre-mask sets."""
    n = len(sec["lo"])
    R = start_set(n)
    A, pre = [], []
    for g in range(G):
        R = run_frames(R, sec["D"][:, g], fwd)
        pre.append(R)
        R = R & gate_mask(sec["lo"][:, g], sec["hi"][:, g], shrink)
        A.append(R)
    return A, pre


def classify(sec):
    n = len(sec["lo"])
    # impossible?  (full openings)
    A_full, pre_full = forward_pass(sec, 0)
    impossible = ~A_full[-1].any((1, 2))
    # fair?  (shrunk openings + no traps)
    A, _ = forward_pass(sec, SLACK)
    survivable = A[-1].any((1, 2))
    masks = [gate_mask(sec["lo"][:, g], sec["hi"][:, g], SLACK) for g in range(G)]
    co = masks[G - 1] & np.ones((n, Y, NV), dtype=bool)
    trap = np.zeros(n, dtype=bool)
    for g in range(G - 2, -1, -1):
        reach_next = masks[g] & run_frames(masks[g + 1] & np.ones_like(co), sec["D"][:, g + 1], bwd)
        co = masks[g] & run_frames(co, sec["D"][:, g + 1], bwd)
        # trap: player can be here and sees the next gate is passable, yet it is a dead end
        trap |= (A[g] & reach_next & ~co).any((1, 2))
    fair = survivable & ~trap
    # near-miss margin for impossible sections: rows between reachable heights
    # and the opening, at the gate where the section became impossible
    margin = np.full(n, -1)
    rows = np.arange(Y)[None, :]
    alive = np.ones(n, dtype=bool)
    for g in range(G):
        died = alive & ~A_full[g].any((1, 2))
        if died.any():
            ys = pre_full[g][died].any(2)                      # reachable heights
            lo, hi = sec["lo"][died, g][:, None], sec["hi"][died, g][:, None]
            d = np.where(rows < lo, lo - rows, np.where(rows > hi, rows - hi, 0))
            d = np.where(ys, d, 10 ** 6).min(1)
            margin[died] = d
        alive &= ~died
    return impossible, fair & ~impossible, margin


def sample_class(n, want_impossible, batch=40_000):
    keys = ("lo", "hi", "D", "tight")
    got = {k: [] for k in keys}
    got["margin"] = []
    count = 0
    while count < n:
        sec = generate(batch)
        imp, fair, margin = classify(sec)
        sel = imp if want_impossible else fair
        for k in keys:
            got[k].append(sec[k][sel])
        got["margin"].append(margin[sel])
        count += sel.sum()
    return {k: np.concatenate(v)[:n] for k, v in got.items()}


# ---------------------------------------------------------------- skill bot
def bot_pass_rate(sec, delay, lapse, lead=3.0):
    """Simple human-like controller: steer toward the next opening's centre
    using what it saw `delay` frames ago; with prob `lapse` per frame it
    presses the wrong input.  Returns survived flags (full openings)."""
    n = len(sec["lo"])
    centre = (sec["lo"] + sec["hi"]) / 2
    y = np.clip(centre[:, 0] - 0.0, 0, Y - 1).astype(float)
    v = np.zeros(n)
    hist = [(y.copy(), v.copy())] * (delay + 1)
    alive = np.ones(n, dtype=bool)
    for g in range(G):
        for t in range(1, sec["D"][:, g].max() + 1):
            live = sec["D"][:, g] >= t
            oy, ov = hist[0]
            target = centre[:, g]
            thrust = (target - (oy + lead * ov)) > 0
            flip = RNG.random(n) < lapse
            thrust = thrust ^ flip
            v2 = np.clip(v + np.where(thrust, 1, -1), -VMAX, VMAX)
            y2 = y + v2
            hit = (y2 > Y - 1) | (y2 < 0)
            y2 = np.clip(y2, 0, Y - 1)
            v2 = np.where(hit, 0, v2)
            y = np.where(live, y2, y)
            v = np.where(live, v2, v)
            hist = hist[1:] + [(y.copy(), v.copy())]
        alive &= (y >= sec["lo"][:, g]) & (y <= sec["hi"][:, g])
    return alive


# ------------------------------------------------------------- distributions
def tv(a, b):
    keys = np.union1d(a, b)
    pa = np.array([(a == k).mean() for k in keys])
    pb = np.array([(b == k).mean() for k in keys])
    return 0.5 * np.abs(pa - pb).sum()


def look(sec):
    """What a player sees: number of tight gates, biggest opening move, fastest gate spacing."""
    jump = np.abs(np.diff((sec["lo"] + sec["hi"]) // 2, axis=1)).max(1)
    return sec["tight"].sum(1) * 10_000 + (jump // 4) * 100 + sec["D"].min(1)


# --------------------------------------------------------------------- main
def main():
    print("=" * 72)
    print("1. GENERATOR: what every section is made of")
    raw = generate(60_000)
    imp, fair, margin = classify(raw)
    amb = ~imp & ~fair
    print(f"   raw sections: impossible {imp.mean():.2%}, fair {fair.mean():.2%}, "
          f"ambiguous (never shown) {amb.mean():.2%}")
    print(f"   closed gates (walls): {int((raw['hi'] < raw['lo']).sum())}  -- every gate has an opening "
          f">= {W_TIGHT} cells")
    p_nat = imp.sum() / (imp.sum() + fair.sum())
    print(f"   natural impossible rate of the game generator: {p_nat:.2%}")

    print("\n2. NEAR MISSES: impossible sections, how far out of reach was the opening")
    I = sample_class(20_000, True)
    m = I["margin"]
    for lo_, hi_, lab in [(1, 1, "1 cell"), (2, 2, "2 cells"), (3, 4, "3-4 cells"), (5, 10 ** 6, "5+ cells")]:
        print(f"   {lab:9s}: {np.mean((m >= lo_) & (m <= hi_)):6.2%}")
    print(f"   (screen = {Y} cells, opening = {W_TIGHT}-{W_NORM} cells; median miss {np.median(m):.0f} cell)")

    print("\n3. ZERO EDGE: perfect player (solver) on real sections, construction B")
    n = 200_000
    alive = np.ones(n, dtype=bool)
    res = {}
    for k in range(1, K_MAX + 1):
        alive &= RNG.random(n) >= q[k]        # impossible section -> no one survives; fair -> solver survives
        res[k] = alive.mean() * M[k]
    for k in (1, 4, 12, 20, 30, 50):
        se = np.sqrt(M[k] - 1) / np.sqrt(n)
        print(f"   cash out at {k*SECTION_M:6d} m: payout {M[k]:6.2f}x  RTP {res[k]:.4f}  (1 +/- {2*se:.4f})")
    F = sample_class(5_000, False)
    A, _ = forward_pass(F, SLACK)
    print(f"   solver re-check: {int(A[-1].any((1, 2)).sum())}/5000 fair sections survivable with "
          f"{SLACK}-cell slack; {int((~forward_pass(sample_class(2000, True), 0)[0][-1].any((1,2)) ).sum())}/2000 impossible confirmed")

    print("\n4. SKILL: bots of different skill on FAIR sections (pass rate per section)")
    F = sample_class(20_000, False)
    rows = []
    for name, d, e in [("expert", 0, 0.00), ("strong", 1, 0.01), ("good", 2, 0.02),
                       ("average", 3, 0.04), ("casual", 4, 0.07)]:
        s = bot_pass_rate(F, d, e).mean()
        rows.append((name, s))
        rtp = "  ".join(f"{km}km {s ** (km * 1000 // SECTION_M):.3f}" for km in (1, 3, 5))
        print(f"   {name:8s} (delay {d}f, lapse {e:.0%}): pass {s:.3f}   RTP if cashing at  {rtp}")

    print("\n5. NATURAL LOOK: impossible vs fair sections, and early vs late")
    I2 = sample_class(20_000, True)
    F2 = sample_class(20_000, False)
    F3 = sample_class(20_000, False)
    print(f"   fair early vs fair late (same generator): TV {tv(look(F2), look(F3)):.4f} (noise)")
    print(f"   impossible early vs late:                 TV {tv(look(I), look(I2)):.4f} (noise)")
    print(f"   tight gates per section: fair {F2['tight'].sum(1).mean():.2f}, impossible {I['tight'].sum(1).mean():.2f}")
    print(f"   biggest opening move: fair {np.abs(np.diff((F2['lo']+F2['hi'])//2,axis=1)).max(1).mean():.1f}, "
          f"impossible {np.abs(np.diff((I['lo']+I['hi'])//2,axis=1)).max(1).mean():.1f} cells")


if __name__ == "__main__":
    main()
