"""RING: two fighters on a tournament ring.  144 BPM, 24 fps, 10 frames a beat, 40 a bar.  (id, first frame, frames)"""
SHOTS = [('k1', 0, 80), ('k2', 80, 80), ('k3', 160, 80), ('k4', 240, 80), ('k5', 320, 80), ('k6', 400, 80), ('k7', 480, 80)]
START = {s: a for s, a, n in SHOTS}
LEN = {s: n for s, a, n in SHOTS}
N = 560
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
