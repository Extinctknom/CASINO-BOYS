# Jetpack Runner — 0% House Edge at Optimal Play

Proofs for the game design, plus a simulation (`sim.py`) that checks every claim numerically.

**What is proven here**

| # | Claim | Status |
|---|---|---|
| T1 | A perfect player gets exactly 100% RTP, whatever cash-out rule they use | Proven (martingale) and simulated |
| T2 | An imperfect player gets less than 100%; all house revenue comes from skill mistakes | Proven and simulated |
| T3 | Impossible sections produced "naturally" by the generator and impossible sections produced by rolling q(k) are **the same probability distribution**. No player or statistician can tell them apart | Proven (exact formula) and simulated |
| T4 | Hand-picking impossible sections that *look* survivable ("near-miss engineering") **changes the distribution and is detectable** | Proven and simulated |
| — | "A player never feels annoyed" | **Not provable.** Feelings are not a mathematical object. See §6 |

---

## 1. Setup

- A run is a sequence of sections (checkpoints) k = 1, 2, …, K.
- Cashing out after checkpoint k pays **M(k)** × stake, with M(0) = 1 and M non-decreasing.
- A section is **impossible** if the perfect-play solver finds no path through it.
- Let A_k = 1 if the player is still alive after checkpoint k, otherwise 0. A_0 = 1.
- Let 𝓕_k be everything the player has seen up to checkpoint k.

**Design equation.** The probability that section k is impossible is

> **q(k) = 1 − M(k−1) / M(k)**

Example used in the simulation: M(k) = 1 + 0.1k, so q(1) = 9.09%, q(10) = 5.00%, q(50) = 1.67%.

## 2. Theorem 1: perfect play has exactly 0% house edge, for any cash-out strategy

Let X_k = M(k)·A_k (what the player would receive by cashing out now). A perfect player survives section k if and only if it is possible, which has probability 1 − q(k), independent of 𝓕_{k−1}. So

E[X_k | 𝓕_{k−1}] = M(k) · A_{k−1} · (1 − q(k)) = M(k) · A_{k−1} · M(k−1)/M(k) = X_{k−1}.

So X_k is a **martingale**. Let τ ≤ K be any cash-out rule that uses only what the player has seen: fixed distance, "stop after a scary section", a coin flip, anything. By the optional stopping theorem,

> **E[payout] = E[X_τ] = X_0 = M(0) = 1.**

RTP is exactly 100%. No timing strategy can beat it or be beaten by it. ∎

## 3. Theorem 2: the house earns only from skill mistakes

Suppose the player clears a *possible* section k with probability s_k ≤ 1, independent of the hazard. Then

E[X_k | 𝓕_{k−1}] = s_k · X_{k−1} ≤ X_{k−1}

so X is a supermartingale and RTP ≤ 1. For a fixed cash-out at k with constant skill s:

> **RTP = s^k, house edge = 1 − s^k.**

With s = 1 (perfect play) the edge is 0, so all house revenue comes from skill. ∎

## 4. Theorem 3: "natural" and "rolled" impossible sections are identical

Let P_θ be the generator's distribution over section layouts, I the set of impossible layouts, and p = P_θ(I).

- **Construction A (natural):** draw a layout L ~ P_θ.
- **Construction B (rolled):** draw H ~ Bernoulli(q). If H = 1, draw L ~ P_θ(· | I); otherwise draw L ~ P_θ(· | not I).

By the law of total probability, for any set of layouts S:

P_B(S) = q · P_θ(S | I) + (1 − q) · P_θ(S | not I)
P_A(S) = p · P_θ(S | I) + (1 − p) · P_θ(S | not I)

So the total variation distance is exactly

> **TV(A, B) = |q − p|.**

When q = p it is **0**: the two constructions produce the same distribution of everything a player can observe, including layout, gap sizes, obstacle timing, and where and how they die. By Le Cam's lemma, any test trying to tell A from B has error rate ≥ (1 − TV)/2 = 50%, which is a coin flip. That holds for any number of sections observed, since independent copies of identical distributions remain identical.

**Consequence:** "forced loss" and "natural loss" are not two different things. With the rate set correctly, B is simply a way to *sample* the natural generator that hits the target rate exactly. ∎

## 5. Theorem 4: near-miss engineering breaks T3 and is detectable

Suppose impossible layouts are drawn from some other distribution Q instead of P_θ(· | I). For example, Q could keep only layouts that *look* almost survivable. Then

> **TV(natural, engineered) = q · TV(Q, P_θ(· | I)) > 0**

and roughly 1 / TV² observed sections are enough to detect it. In the simulation, restricting impossible sections to "only one tight gate" gave TV ≈ 0.09 at k = 1, which is detectable within a few hundred sections.

**This is the line between a fair game and a rigged one.** Impossible sections must be ordinary draws from the same generator: no selecting, styling or timing them to make the player blame themselves. Near-miss manipulation is also specifically restricted by gambling regulators in many jurisdictions.

## 6. What cannot be proven: "the player never feels annoyed"

How a player feels is psychology, not math. What T3 *does* guarantee is the strongest honest version: **a random loss looks exactly like a typical section of the game, no more and no less.** Some impossible sections will look obviously impossible, and some will look like near misses, in exactly the proportions the generator naturally produces. Trying to push that proportion toward "looks like your own fault" is the T4 violation above.

## 7. Practical finding: calibrate exactly, or sample with construction B

The simulation tuned the generator's difficulty θ(k) by Monte Carlo (400,000 sections) so that P(impossible) = q(k). The calibration sample landed about 0.1 percentage points off at every checkpoint, and because one sample was shared, the error **compounded across checkpoints**:

| Cash-out at | Construction A (calibrated θ) | Construction B (rolled q) | Theory |
|---|---|---|---|
| 1 | 1.0012 | 1.0009 | 1.0000 |
| 10 | 1.0098 | 0.9990 | 1.0000 |
| 50 | **1.0265** (player edge +2.65%) | 0.9936 (within noise) | 1.0000 |

Survival to k is a product of k per-section rates, so a small per-section error ε becomes roughly kε at distance k. **Recommendation:** use construction B. Roll the hazard with the exact q(k) from the seed, then draw the layout from the generator conditioned on possible or impossible (by rejection sampling, as `sim.py` does). By T3 this is *the same distribution* as the natural generator, and the rate is exact. The alternative is computing P_θ(I) exactly, for example by dynamic programming over the solver's state space, rather than estimating it by sampling.

## 8. Simulation results (`python3 sim.py`)

Toy physics: 16 rows, 8 gates per section, gap centre random-walks up to 4 rows, jetpack moves up to 3 rows between gates, normal gap width 4, tight gap width 1. Difficulty θ = chance a gate is tight. An exact reachability solver decides possible or impossible.

**T1, perfect player, construction B:** RTP 1.0009 / 0.9990 / 0.9936 at k = 1 / 10 / 50 (all within sampling noise of 1). Adaptive and random cash-out rules under A track the same calibration offset as the fixed rules, as T1 predicts.

**T2, imperfect players (construction B), RTP vs theory s^k:**

| Skill per section | k = 5 | k = 10 | k = 20 |
|---|---|---|---|
| 0.999 | 0.997 (0.995) | 0.995 (0.990) | 0.987 (0.980) |
| 0.995 | 0.976 (0.975) | 0.955 (0.951) | 0.906 (0.905) |
| 0.99 | 0.954 (0.951) | 0.906 (0.904) | 0.823 (0.818) |
| 0.97 | 0.859 (0.859) | 0.739 (0.737) | 0.546 (0.544) |

**T3 / T4, total variation distance of everything visible vs the pure generator:**

| Checkpoint | Sampling noise floor | B (rolled) | Near-miss engineered |
|---|---|---|---|
| k = 1 | 0.0053 | 0.0040 | **0.0901** |
| k = 10 | 0.0058 | 0.0046 | **0.0452** |
| k = 50 | 0.0043 | 0.0055 | **0.0161** |

B is within sampling noise of the natural generator, so it is indistinguishable. Near-miss engineering is 3–17× above the noise floor, so it is detectable.

## 9. Requirements for the real game

1. **q(k) and the multiplier table are fixed and published.** They never depend on balance, streaks, bet size or house P&L. Any of those would break T1.
2. **Provably fair seeds.** Commit to a hash before each run and reveal the seed after, so anyone can replay the run and check the hazard rolls and layouts.
3. **The solver must model human-achievable play.** The toy solver is frame-perfect. In the real game, "possible" needs a reaction-time and precision margin, otherwise "0% at optimal play" only holds on paper.
4. **No input or hitbox manipulation.** Every outcome comes from the published generator, the physics and the player's real inputs.
5. **Legal review.** Real-money skill/chance hybrids are regulated differently by jurisdiction.

## 10. Chosen design: constant visible difficulty, rising hazard (`sim_rising.py`)

- Every section is generated at the **same difficulty θ**: same obstacle density, gap sizes and look from start to finish.
- The impossible-section chance rises with distance: **q(k) = min(0.3% · k, 8%)**, with 250 m per section.
- Payout: **M(k) = ∏_{j≤k} 1/(1 − q(j))**. T1 still applies, since it only needs q and M to match, so the edge is exactly 0% at optimal play.
- Section k: roll the hazard with q(k), then draw an ordinary layout from the constant-θ generator conditioned on impossible or possible. Impossible layouts are never hand-picked.

| Distance | q(k) | Perfect player still alive | Payout |
|---|---|---|---|
| 250 m | 0.3% | 99.7% | 1.00× |
| 1 km | 1.2% | 97.0% | 1.03× |
| 2 km | 2.4% | 89.7% | 1.12× |
| 3 km | 3.6% | 78.9% | 1.27× |
| 5 km | 6.0% | 52.6% | 1.90× |
| 7.5 km | 8.0% | 24.3% | 4.12× |
| 10 km | 8.0% | 10.6% | 9.48× |
| 12.5 km | 8.0% | 4.6% | 21.83× |

**Simulation:** perfect-player RTP is 1.0001 / 0.9999 / 1.0002 / 0.9997 / 0.9974 / 0.9991 at 250 m / 1 / 3 / 5 / 7.5 / 12.5 km, and 1.0002 for random cash-out, all within noise of 1. Imperfect players match s^k to within 0.004.

**Same look early and late:** impossible layouts at 250 m vs 12.5 km have TV distance 0.0025 against a noise floor of 0.0041, so they are identical. Possible layouts likewise. What changes with distance is only *how often* an impossible section appears, and that rate is published in q(k).
