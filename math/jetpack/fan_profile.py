"""
Comparison profile based on the gameplay parameters of a fan remake
(KingDubDub/Jetpack-Joyride-CE, pre-rewrite version c35748b, TI-84 CE).
Only numeric gameplay parameters are used (speeds, sizes, spawn odds, timings);
no code, art or level data.  It is a FAN approximation, not the original game.

Fan remake parameters (pixels, 24 fps):
  player: top y in [20,185] (166 positions), 37 px tall; each frame thrust/fall
          changes speed by 1 px/frame, |speed| <= 12 px/frame
  scroll: starts 6 px/frame, rises to 12 px/frame over ~3.6 min
  spawn roll (0..30) whenever the spawn timer runs out:
      0      laser formation (1, 2, 4, 4 or 7 beams, 12 px; warn ~44 frames,
             fire 55 frames; 7-beam formation fires outer then inner)
      1-2    coins (harmless)
      3-9    homing missile: tracks your height at 2 px/frame, flies at scroll+8
      10-29  zapper: vertical (2/3, 50-70 px tall) or horizontal (1/3, 10 px tall,
             68-88 px long); next spawn after 140-200 px (+length if horizontal)
Missiles are modelled with the solver's lock model (lock LOCK frames before
impact, radius MISSILE_R) - an approximation of continuous 2 px/frame tracking.

This file reruns the model_full solver with this physics and generator, at the
fan remake's start speed (6), mid speed (9) and top speed (12).
"""
import numpy as np
import model_full as mf

PLAY_LO, PLAY_HI, H = 20, 185, 37
Y = PLAY_HI - PLAY_LO + 1           # 166 player-top positions
VMAX = 12
FPS = 24
T = 72                              # 3-second strip
LOCK, MISSILE_R = 8, 31
SLACK_PX = 3                        # ~2% of play height, same share as 1 cell of 48
NAMES = ["vzapper", "hzapper", "missile", "laser"]
RNG = np.random.default_rng(11)


def configure():
    mf.Y, mf.VMAX, mf.NV, mf.T = Y, VMAX, 2 * VMAX + 1, T
    mf.ROWS = np.arange(Y)
    mf.MOVES = [(vi, max(-VMAX, min(VMAX, vi - VMAX + a))) for vi in range(mf.NV) for a in (1, -1)]
    mf.NAMES = NAMES


def forbid(F, t, a, b):
    """Screen rows [a,b] are deadly at frame t -> forbid player tops overlapping them."""
    lo = max(0, a - (H - 1) - PLAY_LO)
    hi = min(Y - 1, b - PLAY_LO)
    if 1 <= t <= T and lo <= hi:
        F[t, lo:hi + 1] = True


def generate(n, s):
    """Strips at constant scroll speed s.  Spawn process run from frame -260 so that
    obstacles already on their way are included."""
    F = np.zeros((n, T + 1, Y), dtype=bool)
    tag = np.zeros((n, T + 1, len(NAMES)), dtype=bool)
    counts = np.zeros((n, len(NAMES)), dtype=np.int64)
    lock = np.full((n, 4), -1)
    hit = np.full((n, 4), -1)
    for i in range(n):
        spawn = RNG.integers(0, 200)
        missile_delay = 0
        laser_busy = -10 ** 9
        nm = 0
        for f in range(-260, T + 1):
            missile_delay -= s + 8
            if spawn < 1 and f >= laser_busy:
                r = RNG.integers(0, 31)
                if r == 0 and missile_delay <= 0:
                    form = RNG.integers(0, 5)
                    ys = [[114], [24, 204], [24, 144, 174, 204], [24, 54, 84, 204],
                          [24, 54, 84, 114, 144, 174, 204]][form]
                    life = [108] * len(ys) if form < 4 else [108, 108, 216, 216, 216, 108, 108]
                    hit_any = False
                    for ly, L in zip(ys, life):
                        for t in range(f + L - 63, f + L - 8):
                            forbid(F[i], t, ly, ly + 11)
                            if 1 <= t <= T:
                                tag[i, t, 3] = True; hit_any = True
                    counts[i, 3] += hit_any
                    laser_busy = f + max(life)
                    spawn = s * 40
                elif r < 3 and missile_delay <= 0:
                    spawn = 500
                elif 3 <= r < 10:
                    # missile: from x=1466 at s+8 px/frame; overlaps player x when x in [53, 88]
                    t_hit = f + int(np.ceil((1466 - 88) / (s + 8)))
                    t_lock = t_hit - LOCK
                    if 1 <= t_lock and t_hit <= T and nm < 4 and (lock[i] < 0).all() | (hit[i].max() < t_lock):
                        lock[i, nm], hit[i, nm] = t_lock, t_hit
                        tag[i, t_hit, 2] = True
                        counts[i, 2] += 1
                        nm += 1
                    missile_delay = 1466
                elif r < 30:
                    length = RNG.integers(2, 5) * 10
                    if RNG.integers(0, 3):          # vertical
                        zy = 20 * RNG.integers(1, 8 - length // 20 + 1)
                        # hitbox x [zx-14, zx-5] vs player x [26,43] -> zx in [31,57]
                        hit_any = False
                        for k in range(0, 400):
                            zx = 351 - s * k
                            if zx < 31:
                                break
                            if zx <= 57:
                                forbid(F[i], f + k, zy + 2, zy + length + 31)
                                if 1 <= f + k <= T:
                                    tag[i, f + k, 0] = True; hit_any = True
                        counts[i, 0] += hit_any
                        spawn = RNG.integers(140, 201)
                    else:                            # horizontal
                        zy = 20 * RNG.integers(1, 11) - 5
                        hit_any = False
                        for k in range(0, 400):
                            zx = 351 - s * k
                            if zx + 8 + length + 47 < 24:
                                break
                            if zx + 8 <= 43:
                                forbid(F[i], f + k, zy, zy + 9)
                                if 1 <= f + k <= T:
                                    tag[i, f + k, 1] = True; hit_any = True
                        counts[i, 1] += hit_any
                        spawn = length + RNG.integers(140, 201)
            else:
                spawn -= s
    return dict(F=F, lock=lock, hit=hit, tag=tag, counts=counts, tight=np.zeros(n, dtype=np.int64))


def classify(sec, s):
    F = sec["F"]
    n = F.shape[0]
    Rn, recn = mf.forward(sec, F, MISSILE_R, record=True)
    impossible = ~Rn.any((1, 2))
    Fs = mf.adjust(F, SLACK_PX)
    Rs, recs = mf.forward(sec, Fs, MISSILE_R + SLACK_PX, record=True)
    survivable = Rs.any((1, 2))
    look = int((320 - 24) / s)
    co = mf.backward(sec, Fs, MISSILE_R + SLACK_PX, T, 0)
    trap = np.zeros(n, dtype=bool)
    for t in range(6, T - 6, 6):
        safe = mf.backward(sec, Fs, MISSILE_R + SLACK_PX, min(T, t + look), t)[t]
        trap |= ~mf.in_flight(sec, t) & (recs[t] & safe & ~co[t]).any((1, 2))
    fair = survivable & ~trap & ~impossible
    margin = np.full(n, -1)
    todo = impossible.copy()
    for k in (2, 4, 6, 9, 12, 18, 24, 36):
        if not todo.any():
            break
        idx = np.where(todo)[0]
        sub = {kk: v[idx] for kk, v in sec.items()}
        Rk, _ = mf.forward(sub, mf.adjust(F[idx], -k), MISSILE_R - k)
        ok = Rk.any((1, 2))
        margin[idx[ok]] = k
        todo[idx[ok]] = False
    margin[todo] = 999
    cause = np.zeros((n, len(NAMES)), dtype=bool)
    alive = np.ones(n, dtype=bool)
    for t in range(1, T + 1):
        died = alive & ~recn[t].any((1, 2)) & impossible
        cause[died] = sec["tag"][died, t]
        alive &= ~died
    return impossible, fair, margin, cause


def main():
    configure()
    print("Fan-remake physics: top speed %.2f play-heights/s, accel %.1f play-heights/s^2"
          % (VMAX * FPS / Y, FPS * FPS / Y))
    print("Our model physics:  top speed %.2f play-heights/s, accel %.1f play-heights/s^2\n"
          % (2 * 16 / 48, 16 * 16 / 48))
    for s in (6, 9, 12):
        # impossibility on a large sample (forward pass only), full classification on a subsample
        n_big, n_small = 12_000, 300
        print(f"=== scroll speed {s} px/frame ({s*FPS} px/s) ===")
        big = generate(n_big, s)
        imp_big = np.zeros(n_big, dtype=bool)
        for a in range(0, n_big, 2000):
            sub = {k: v[a:a + 2000] for k, v in big.items()}
            R, _ = mf.forward(sub, sub["F"], MISSILE_R)
            imp_big[a:a + 2000] = ~R.any((1, 2))
        sec = generate(n_small, s)
        _, fair, _, _ = classify(sec, s)
        idx = np.where(imp_big)[0]
        if len(idx):
            sub = {k: v[idx] for k, v in big.items()}
            _, _, m_imp, c_imp = classify(sub, s)
        print(f"   natural impossible rate: {imp_big.mean():.3%} ({len(idx)} of {n_big:,} strips)")
        print("   obstacles reaching the player per 3 s: " +
              ", ".join(f"{NAMES[j]} {sec['counts'][:, j].mean():.2f}" for j in range(len(NAMES))))
        print(f"   fair {fair.mean():.1%} of {n_small} strips; the rest need pixel-perfect play or hide a dead end")
        if len(idx):
            print("   impossible strips, hazards too big by: " +
                  ", ".join(f"<= {k}px {np.mean(m_imp <= k):.0%}" for k in (2, 4, 6, 12, 24)))
            print("   on screen at death: " + ", ".join(f"{NAMES[j]} {c_imp[:, j].mean():.0%}" for j in range(len(NAMES))))
        print()


if __name__ == "__main__":
    main()
