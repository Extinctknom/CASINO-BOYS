# Jetpack Runner — Definitive Verdict

**Question:** does the design meet every requirement?

1. A skill game
2. 0% house edge with perfect play
3. Losses come 100% from the natural random level system, with no separate "forced loss"
4. No blocked paths: impossible sections are near misses, not walls

**Answer:** yes for 1, 2 and 3, **proven mathematically** and **verified in a realistic physics model**. Requirement 4 is **met for walls** (zero) and **mostly met for near misses**: about 72% of impossible sections miss by 1–2 cells, 24% by 3–4, and 4% by 5 or more. Exact figures, assumptions and what still needs human playtesting are below.

Files: `PROOF.md` (theorems), `model.py` (realistic physics verification), `sim.py`, `sim_rising.py` (earlier toy models).

---

## 1. The design

| Item | Value |
|---|---|
| Section length | 250 m |
| Visible difficulty | **Constant** the whole run: same obstacle density, opening sizes and spacing |
| Chance a section is impossible | q(k) = min(0.3% × k, 8%): 0.3% at 250 m, rising to 8% at 6.75 km, then flat |
| Payout for cashing out after section k | **M(k) = ∏ 1 / (1 − q(j))** for j = 1…k |
| How section k is produced | Seeded roll with chance q(k), then an ordinary layout drawn from the **same generator**, restricted to impossible or fair |

| Distance | Impossible chance | Perfect player still alive | Payout |
|---|---|---|---|
| 250 m | 0.3% | 99.7% | 1.00× |
| 1 km | 1.2% | 97.0% | 1.03× |
| 2 km | 2.4% | 89.7% | 1.12× |
| 3 km | 3.6% | 78.9% | 1.27× |
| 5 km | 6.0% | 52.6% | 1.90× |
| 7.5 km | 8.0% | 24.3% | 4.12× |
| 10 km | 8.0% | 10.6% | 9.48× |
| 12.5 km | 8.0% | 4.6% | 21.83× |

All numbers are adjustable. The math holds for **any** q(k) curve as long as M(k) is computed from it.

## 2. The math (full proofs in `PROOF.md`)

**Theorem 1: 0% edge at perfect play, for every cash-out strategy.**
X_k = M(k) · (alive after k) is a martingale: E[X_k | history] = M(k)(1 − q(k)) · alive = M(k−1) · alive. By optional stopping, any cash-out rule gives E[payout] = M(0) = **1**. ∎

**Theorem 2: the house earns only from skill mistakes.**
If a player clears fair sections with probability s, RTP at distance k is s^k ≤ 1. With s = 1 the edge is 0. ∎

**Theorem 3: there is no forced loss.**
Rolling q and then drawing from the generator's impossible or fair layouts gives exactly the generator's own distribution reweighted to rate q. The impossible layouts are the generator's own impossible layouts, never hand-picked. TV(natural, rolled) = |q − p|. ∎

**Theorem 4: hand-picking near misses would be detectable.**
Drawing impossible layouts from any other distribution Q gives TV = q · TV(Q, natural) > 0, which anyone with the revealed seeds can measure. This design does not do that. ∎

## 3. Realistic physics model (`model.py`)

- Screen 48 cells tall. The jetpack has **momentum**: each frame you thrust (speed +1) or fall (speed −1), with top speed 2 cells/frame. The floor and ceiling stop you.
- A section is 6 zapper gates, 6–10 frames apart. Each gate's opening is 12 cells, or 6 cells ("tight", 35% of gates). The opening position drifts up to 20 cells between gates.
- An **exact solver** tracks every reachable (height, speed) state, so "possible" and "impossible" are exact, not estimated.
- **Fair** means survivable with every opening shrunk by 1 cell on each side (no pixel-perfect play needed) **and** trap-free: a player who sees the current and next gate can never steer into a dead end they couldn't have seen coming.
- Sections that are neither fair nor impossible (borderline) are **never shown**.

## 4. Results

| Requirement | Measured | Verdict |
|---|---|---|
| **No walls** | 0 closed gates in 60,000 sections; every opening ≥ 6 cells | ✅ Met |
| **0% edge** | Perfect-player RTP: 1.0000 (250 m), 1.0000 (1 km), 0.9980 (3 km), 0.9978 (5 km), 0.9934 (7.5 km), 0.9970 (12.5 km). All within 2 standard errors of 1 | ✅ Met |
| **Fair sections truly survivable** | 5,000 / 5,000 survivable with 1-cell slack | ✅ Met |
| **Impossible sections truly impossible** | 2,000 / 2,000 confirmed by the solver | ✅ Met |
| **Perfect play never punished unfairly** | 14.75% of raw layouts are borderline (pixel-perfect only, or hidden dead end) and are discarded | ✅ Met |
| **Same look at every distance** | Early vs late sections: TV 0.031 (fair), 0.016 (impossible), within sampling noise | ✅ Met |
| **Near misses** | Miss distance on impossible sections: **1 cell 47%**, **2 cells 25%**, 3–4 cells 24%, 5+ cells 4% | ⚠️ Mostly |
| **Skill matters** | Bot pass rate per fair section falls steeply with reaction delay and input errors (87% → 49% → 32% → 12% → 3%) | ✅ Met, see note |

### What impossible sections look like

The solver confirms none of them are walls: each one fails because an opening drifted slightly too far for the jetpack's momentum. They are not identical to fair sections on average, though. Impossible sections have **more tight gates (3.25 vs 2.03)** and **bigger opening jumps (19.2 vs 11.6 cells)**. That is natural: the generator's impossible layouts are its hardest-looking layouts. To a player, an impossible section looks like one of the hardest sections in the game, and they miss it by a small margin. Making impossible sections look *easier* than this would require hand-picking, which Theorem 4 rules out.

### Note on bots

Even the "expert" bot (zero delay, zero errors) cleared only 87% of fair sections, while the solver proves 100% are survivable. The bot's steering rule is simple, not optimal. The bots show that **skill changes outcomes**, but they don't predict human numbers. Human playtesting does.

## 5. What is 100% certain, and what still needs testing

**Certain (proven and verified):**
- 0% house edge at perfect play, for every cash-out strategy
- No forced losses: every loss comes from the same random generator at a published rate
- No walls: every gate has an opening
- Fair sections never need pixel-perfect play and never contain hidden dead ends
- Sections look the same at every distance

**Depends on the final game, so re-measure on the real build:**
- The exact near-miss split, which depends on the real jetpack physics
- Whether "perfect play" is humanly reachable, which needs human playtests
- How it compares with Jetpack Joyride, which needs the same humans to play both, logging distance at death and a "fair / unfair" rating per death

## 6. Rules the real game must follow, or the proofs stop applying

1. q(k) and M(k) are fixed and published. They never depend on balance, streak, bet size or house results.
2. Seed hash committed before each run, seed revealed after (provably fair).
3. Impossible layouts are drawn from the generator's own impossible set, never selected for how they look.
4. No input lag, hitbox changes or other tampering. Outcomes come only from the generator, physics and the player's real inputs.
5. Legal review for real-money skill/chance games in each target jurisdiction.

---

## 7. Update: full obstacle set (`model_full.py`)

This model adds the standard jetpack-runner hazard types as **original designs**: gates with openings, solid bars, diagonal barriers, spinning barriers, screen-wide beams with a warning, **homing rockets** (they lock onto your height after a warning and hit 6 frames later), and rocket volleys at pre-warned heights. Timing is 16 frames per second with **3-second strips**. The solver is exact. It also tracks the rocket lock height while a rocket is in flight.

**Solver cross-check:** in 1,356 strips that a random-input player survived, the solver called **0** of them impossible.

| Check | Result | Verdict |
|---|---|---|
| Fully blocked frames (walls) | **None** | ✅ |
| Raw strips | 3.15% impossible, 88.67% fair, 8.18% borderline (never shown) | — |
| Obstacles per strip (avg) | gate 2.34, bar 0.72, diagonal 0.59, spinner 0.59, beam 0.67, rocket 0.58, volley 0.44 | — |
| **Near misses** | 1 cell **58.4%**, 2 cells **27.5%**, 3–4 cells 13.5%, 5+ cells **0.6%** | ✅ 86% within 2 cells, 99.4% within 4 |
| 0% edge | RTP 1.0002 / 1.0001 / 1.0001 / 1.0012 / 1.0011 / 1.0185 at strips 1 / 4 / 12 / 20 / 30 / 50, all within 2 standard errors of 1 | ✅ |

**What causes impossible strips:** at the moment of death, a gate was on screen 97% of the time. Bars, diagonals and spinners each appeared about 1% of the time, and beams and rockets 0%. In this tuning, beams and rockets are **skill-only obstacles**: a perfect player can always dodge them, so they kill only through mistakes. Impossible strips are dominated by gate sequences that drift slightly too far for the jetpack's momentum.

**Look, fair vs impossible:** impossible strips have more gates (3.51 vs 2.31) and more tight gates (2.21 vs 1.12), and slightly fewer of the other obstacles. They look like the gate-heaviest strips in the game.

---

## 8. Comparison with a fan remake of the original game (`fan_profile.py`)

**Source:** gameplay parameters (speeds, sizes, spawn odds, timings) from the most-starred open-source fan remake, KingDubDub/Jetpack-Joyride-CE (pre-rewrite version c35748b). Only numbers were used, no code or art. It is a **fan approximation** of Jetpack Joyride, not the original. Missiles are modelled with the solver's lock approximation.

| | Fan remake | Our model |
|---|---|---|
| Jetpack top vertical speed | **1.73** play-heights/s | 0.67 play-heights/s |
| Jetpack acceleration | 3.5 play-heights/s² | 5.3 play-heights/s² |
| Main obstacle | Single zapper bar covering ~25–40% of the column | Wall with an opening, blocking 75–88% of the column |
| Obstacles per 3 s | 2.6 (start speed) → 3.8 (mid) → 4.9 (top speed) | ~5.5, constant |
| **Naturally impossible strips** | **0 of 36,000** at all three speeds | ~3% |
| Fair strips (no pixel-perfect play, no hidden dead ends) | 100% (start), 98.7% (mid), **76.3% (top speed)** | 88.7% |

### What this means

1. **A Jetpack Joyride-style generator never produces impossible strips naturally.** In 36,000 strips at start, mid and top speed: zero. That game really is 100% skill. Its difficulty comes from speed and precision (at top speed a quarter of strips need near-pixel-perfect play), never from impossibility.
2. **So the 0% cap cannot be "natural" with Jetpack Joyride-style obstacles.** Construction B can only draw impossible strips the generator actually produces. With a natural rate of about 0, every impossible strip would be an extreme layout the normal game essentially never shows. Players would see strips that look unlike the rest of the game, and anyone checking the revealed seeds could measure the difference (TV ≈ q).
3. **That is why our design is harsher per obstacle.** Walls with openings plus a slower vertical speed make impossible layouts occur naturally (~3%) within the normal look of the game. That is what keeps cap deaths natural (Theorem 3) and makes 86% of them 1–2-cell near misses.
4. **Design target:** the generator's natural impossible rate should sit in the same range as the q(k) curve (0.3–8%). A generator that looks like Jetpack Joyride but is about 2–3× tighter (narrower openings, slower climb, denser groups) can do this. A generator identical to Jetpack Joyride cannot.
