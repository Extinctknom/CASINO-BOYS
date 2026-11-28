"""
Rising hazard, constant visible difficulty.

Design:
  - every section is generated at the SAME difficulty theta (constant look)
  - the impossible-section chance q(k) rises with distance (few early deaths,
    more later), q(k) = min(Q_STEP * k, Q_MAX)
  - payout M(k) = prod_{j<=k} 1 / (1 - q(j))   -> 0% edge at optimal play (T1)
  - layout for section k: roll hazard with q(k), then draw an ordinary layout
    from the constant-theta generator, conditioned on impossible / possible

Checks:
  1. perfect player RTP = 100% at every cash-out point
  2. imperfect player RTP = s^k
  3. sections look the same at every distance: impossible layouts drawn at
     k=1 vs k=50 have the same distribution (and likewise possible ones)

Run:  python3 sim_rising.py
"""
import numpy as np
import sim

THETA = 0.15           # constant visible difficulty for the whole run
Q_STEP, Q_MAX = 0.003, 0.08
SECTION_M = 250        # metres per section (cosmetic)
K_MAX = 50
RNG = np.random.default_rng(7)

q = np.array([0.0] + [min(Q_STEP * k, Q_MAX) for k in range(1, K_MAX + 1)])
M = 1.0 / np.cumprod(1.0 - q)          # M[0] = 1


def play(n, skill=1.0):
    alive = np.ones((n, K_MAX + 1), dtype=bool)
    cur = np.ones(n, dtype=bool)
    for k in range(1, K_MAX + 1):
        ok = RNG.random(n) >= q[k]               # hazard roll
        if skill < 1.0:
            ok &= RNG.random(n) < skill          # skill mistakes on possible sections
        cur &= ok
        alive[:, k] = cur
    return alive


def draw_sections(k, n):
    """Draw n real layouts for section k at constant THETA, hazard rate q[k]."""
    n_imp = RNG.binomial(n, q[k])
    ui, ci = sim.sample_conditional(THETA, n_imp, True)
    up, cp = sim.sample_conditional(THETA, n - n_imp, False)
    return (ui, ci), (up, cp)


def main():
    p_nat = sim.p_impossible(THETA, *sim.gen_raw(500_000))
    print(f"Constant difficulty theta={THETA}: generator's own impossible rate = {p_nat:.4f}\n")

    print("Distance   q(k)    perfect alive   payout M(k)")
    for k in (1, 2, 4, 8, 12, 16, 20, 27, 30, 40, 50):
        print(f"{k*SECTION_M:6d} m  {q[k]:.3f}   {1/M[k]:12.4f}   {M[k]:9.2f}x")

    n = 400_000
    alive = play(n)
    print(f"\n1. Perfect player RTP ({n:,} runs)")
    for k in (1, 4, 12, 20, 30, 50):
        se = np.sqrt(M[k] - 1) / np.sqrt(n)
        print(f"   cash out at {k*SECTION_M:6d} m: RTP = {(alive[:, k] * M[k]).mean():.4f}  (1.0000 +/- {2*se:.4f})")
    stop = RNG.integers(1, K_MAX + 1, size=n)
    print(f"   random cash-out point:     RTP = {(alive[np.arange(n), stop] * M[stop]).mean():.4f}")

    print("\n2. Imperfect players: RTP (theory s^k)")
    for s in (0.995, 0.99, 0.97):
        a = play(200_000, skill=s)
        row = "  ".join(f"{k*SECTION_M}m: {(a[:, k]*M[k]).mean():.3f} ({s**k:.3f})" for k in (4, 12, 20))
        print(f"   skill {s}:  {row}")

    print("\n3. Do sections look different early vs late? (TV distance, 0 = identical)")
    n_s = 60_000
    imp_early = sim.sample_conditional(THETA, n_s, True)
    imp_late = sim.sample_conditional(THETA, n_s, True)
    imp_late2 = sim.sample_conditional(THETA, n_s, True)
    pos_early = sim.sample_conditional(THETA, n_s, False)
    pos_late = sim.sample_conditional(THETA, n_s, False)
    f = lambda uc: sim.features(*uc, THETA)
    print(f"   impossible @250m vs impossible @12.5km: {sim.tv(f(imp_early), f(imp_late)):.4f}"
          f"   (noise floor {sim.tv(f(imp_late), f(imp_late2)):.4f})")
    print(f"   possible   @250m vs possible   @12.5km: {sim.tv(f(pos_early), f(pos_late)):.4f}")

    # sanity: drawn layouts really are impossible / possible per the solver
    (ui, ci), (up, cp) = draw_sections(30, 20_000)
    assert not sim.feasible(ui, ci, THETA).any() and sim.feasible(up, cp, THETA).all()
    print(f"\n   solver check at section 30: {len(ui)} impossible / {len(up)} possible layouts verified")


if __name__ == "__main__":
    main()
