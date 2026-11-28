"""
Jetpack runner – 0% house edge at optimal play.

Numerical verification of the theorems in PROOF.md:
  T1  perfect player RTP = 100% for ANY cash-out rule (martingale)
  T2  imperfect player RTP = E[s^k] < 100% (house edge comes only from skill)
  T3  "natural" impossible sections (construction A) and "rolled" impossible
      sections (construction B) produce the SAME distribution of levels
  T4  cherry-picking impossible layouts that look survivable (near-miss
      engineering) changes the distribution and is statistically detectable

Toy physics (stand-in for the real game):
  - a section is G gates; the screen has H rows
  - each gate has an open gap; gap centre random-walks (step <= J rows),
    gap width W_NORM or W_TIGHT
  - between gates the jetpack can move at most V rows
  - difficulty theta = probability a gate is "tight"
  - a section is IMPOSSIBLE iff no path exists (exact reachability solver)

Run:  python3 sim.py
"""
import numpy as np

H, G, V, J = 16, 8, 3, 4
W_NORM, W_TIGHT = 4, 1
FULL = (1 << H) - 1
K_MAX = 50
RNG = np.random.default_rng(20261128)


def M(k):
    """Payout multiplier for cashing out at checkpoint k (M(0) = 1)."""
    return 1.0 + 0.1 * np.asarray(k, dtype=float)


def q(k):
    """Required random-loss probability at checkpoint k:  q(k) = 1 - M(k-1)/M(k)."""
    return 1.0 - M(k - 1) / M(k)


# ---------------------------------------------------------------- generator
def gen_raw(n):
    """One section = (u, centres). u[g] < theta  <=>  gate g is tight."""
    u = RNG.random((n, G))
    c = np.empty((n, G), dtype=np.int64)
    c[:, 0] = RNG.integers(0, H, size=n)
    steps = RNG.integers(-J, J + 1, size=(n, G))
    for g in range(1, G):
        c[:, g] = np.clip(c[:, g - 1] + steps[:, g], 0, H - 1)
    return u, c


def open_masks(u, centres, theta):
    tight = u < theta
    w = np.where(tight, W_TIGHT, W_NORM).astype(np.int64)
    lo = np.clip(centres - (w - 1) // 2, 0, H - 1).astype(np.int64)
    hi = np.clip(lo + w - 1, 0, H - 1)
    return ((np.int64(1) << (hi + 1)) - 1) ^ ((np.int64(1) << lo) - 1), tight


def dilate(m):
    out = m.copy()
    for d in range(1, V + 1):
        out |= (m << d) | (m >> d)
    return out & FULL


def feasible(u, centres, theta):
    """Exact perfect-play solver: is there ANY path through the section?"""
    masks, _ = open_masks(u, centres, theta)
    reach = np.full(len(u), FULL, dtype=np.int64)
    for g in range(G):
        reach = dilate(reach) & masks[:, g]
    return reach != 0


def p_impossible(theta, u, c):
    return 1.0 - feasible(u, c, theta).mean()


# --------------------------------------------------------------- calibration
def calibrate(n=400_000):
    """Find theta(k) so that P(impossible | theta(k)) = q(k).
    Common random numbers make P_imp monotone in theta -> exact bisection."""
    u, c = gen_raw(n)
    lo_p, hi_p = p_impossible(0.0, u, c), p_impossible(1.0, u, c)
    thetas = np.zeros(K_MAX + 1)
    for k in range(1, K_MAX + 1):
        target = q(k)
        if not (lo_p <= target <= hi_p):
            raise ValueError(f"q({k})={target:.4f} outside generator range [{lo_p:.4f},{hi_p:.4f}]")
        a, b = 0.0, 1.0
        for _ in range(30):
            mid = (a + b) / 2
            (a, b) = (mid, b) if p_impossible(mid, u, c) < target else (a, mid)
        thetas[k] = (a + b) / 2
    return thetas, lo_p, hi_p


# ---------------------------------------------------------------- play runs
def play(thetas, n_runs, skill=1.0, construction="A"):
    """Returns alive[run, k] = survived checkpoints 1..k, plus tight-gate counts."""
    alive = np.ones((n_runs, K_MAX + 1), dtype=bool)
    tight_counts = np.zeros((n_runs, K_MAX + 1), dtype=np.int64)
    cur = np.ones(n_runs, dtype=bool)
    for k in range(1, K_MAX + 1):
        if construction == "A":            # pure generator, natural impossibility
            u, c = gen_raw(n_runs)
            ok = feasible(u, c, thetas[k])
            tight_counts[:, k] = (u < thetas[k]).sum(1)
        else:                               # roll hazard with prob q(k) -> only rate matters for RTP
            ok = RNG.random(n_runs) >= q(k)
        if skill < 1.0:
            ok &= RNG.random(n_runs) < skill
        cur &= ok
        alive[:, k] = cur
    return alive, tight_counts


def rtp_fixed(alive, k):
    return (alive[:, k] * M(k)).mean()


def rtp_rule(alive, stop_at):
    idx = np.arange(len(alive))
    return (alive[idx, stop_at] * M(stop_at)).mean()


# ------------------------------------------------------ distribution tests
def sample_conditional(theta, n, want_impossible, filt=None):
    out_u, out_c = [], []
    got = 0
    while got < n:
        u, c = gen_raw(4 * n)
        f = feasible(u, c, theta)
        sel = ~f if want_impossible else f
        if filt is not None:
            sel &= filt(u, c, theta)
        out_u.append(u[sel]); out_c.append(c[sel]); got += sel.sum()
    return np.concatenate(out_u)[:n], np.concatenate(out_c)[:n]


def features(u, c, theta):
    """Everything a player could see: tightness pattern + gap movement."""
    nt = (u < theta).sum(1)
    jump = np.abs(np.diff(c, axis=1)).max(1)
    return nt * 32 + jump        # joint histogram key


def tv(a, b):
    keys = np.union1d(a, b)
    pa = np.array([(a == k).mean() for k in keys])
    pb = np.array([(b == k).mean() for k in keys])
    return 0.5 * np.abs(pa - pb).sum()


def section_test(theta, n=200_000):
    p_imp = p_impossible(theta, *gen_raw(1_000_000))
    # A: pure generator
    uA, cA = gen_raw(n)
    # A': independent pure generator (baseline sampling noise)
    uA2, cA2 = gen_raw(n)
    # B: roll hazard with prob p_imp, then draw from conditional generator
    n_imp = RNG.binomial(n, p_imp)
    ui, ci = sample_conditional(theta, n_imp, True)
    up, cp = sample_conditional(theta, n - n_imp, False)
    uB, cB = np.concatenate([ui, up]), np.concatenate([ci, cp])
    # C: near-miss engineering – impossible sections restricted to ones with
    #    only ONE tight gate ("you almost made it")
    one_tight = lambda u, c, t: (u < t).sum(1) == 1
    uc, cc = sample_conditional(theta, n_imp, True, one_tight)
    uC, cC = np.concatenate([uc, up]), np.concatenate([cc, cp])
    fA, fA2, fB, fC = (features(x, y, theta) for x, y in [(uA, cA), (uA2, cA2), (uB, cB), (uC, cC)])
    return p_imp, tv(fA, fA2), tv(fA, fB), tv(fA, fC)


# --------------------------------------------------------------------- main
def main():
    print("=== Calibration: theta(k) so that P(no path) = q(k) = 1 - M(k-1)/M(k) ===")
    thetas, lo_p, hi_p = calibrate()
    print(f"generator range: P_imp in [{lo_p:.4f}, {hi_p:.4f}]")
    for k in (1, 2, 5, 10, 20, 35, 50):
        print(f"  k={k:2d}  M={M(k):4.1f}x  q={q(k):.4f}  theta={thetas[k]:.4f}")

    n = 400_000
    print(f"\n=== T1: perfect player, construction A (pure generator), {n:,} runs ===")
    alive, tc = play(thetas, n)
    se = lambda k: M(k) * np.sqrt((1 / M(k)) * (1 - 1 / M(k)) / n)
    for k in (1, 5, 10, 20, 35, 50):
        print(f"  cash out at {k:2d}: RTP = {rtp_fixed(alive, k):.4f}  (theory 1.0000 +/- {2*se(k):.4f})")
    # adaptive rule: stop after first section with >= 3 tight gates (uses observed history)
    hit = tc[:, 1:] >= 3
    stop = np.where(hit.any(1), hit.argmax(1) + 1, K_MAX)
    print(f"  adaptive rule (stop after a section with >=3 tight gates): RTP = {rtp_rule(alive, stop):.4f}")
    stop = RNG.integers(1, K_MAX + 1, size=n)
    print(f"  random cash-out point:                                       RTP = {rtp_rule(alive, stop):.4f}")

    print(f"\n=== T1: perfect player, construction B (roll q(k)), {n:,} runs ===")
    aliveB, _ = play(thetas, n, construction="B")
    for k in (1, 10, 50):
        print(f"  cash out at {k:2d}: RTP = {rtp_fixed(aliveB, k):.4f}")

    print("\n=== T2: imperfect players (house edge comes only from skill) ===")
    for s in (0.999, 0.995, 0.99, 0.97):
        a, _ = play(thetas, 200_000, skill=s, construction="B")
        row = "  ".join(f"k={k}: {rtp_fixed(a, k):.3f} (th {s**k:.3f})" for k in (5, 10, 20))
        print(f"  skill {s}:  {row}")

    print("\n=== T3/T4: can anyone tell how impossible sections were produced? ===")
    print("  TV distance of visible features vs pure generator (0 = identical)")
    for k in (1, 10, 50):
        p_imp, base, tvB, tvC = section_test(thetas[k])
        print(f"  theta(k={k:2d}) P_imp={p_imp:.4f}:  noise floor {base:.4f} | "
              f"B rolled {tvB:.4f} | C near-miss-engineered {tvC:.4f}")


if __name__ == "__main__":
    main()
