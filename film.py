"""WHITE HOUSE: THE REBUILD timeline: 42 shots x 240 frames = 10,080 frames (420 s) at 24 fps / 144 BPM."""
SHOTS = [(f'w{i}', (i - 1) * 240, 240) for i in range(1, 43)]
START = {s: a for s, a, n in SHOTS}
LEN = {s: n for s, a, n in SHOTS}
N = 10080
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
