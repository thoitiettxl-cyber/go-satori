"""TRUMP: THE STRIKER timeline: 24 shots x 80 frames = 1,920 frames (80 s) at 24 fps / 144 BPM."""
SHOTS = [(f't{i}', (i - 1) * 80, 80) for i in range(1, 25)]
START = {s: a for s, a, n in SHOTS}
LEN = {s: n for s, a, n in SHOTS}
N = 1920
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
