"""XAY KENH YOUTUBE procedural motion-comic timeline: 16 shots x 480 frames = 7,680 frames (320 s) at 24 fps."""
SHOTS = [('y1', 0, 480), ('y2', 480, 480), ('y3', 960, 480), ('y4', 1440, 480), ('y5', 1920, 480), ('y6', 2400, 480), ('y7', 2880, 480), ('y8', 3360, 480), ('y9', 3840, 480), ('y10', 4320, 480), ('y11', 4800, 480), ('y12', 5280, 480), ('y13', 5760, 480), ('y14', 6240, 480), ('y15', 6720, 480), ('y16', 7200, 480)]
START = {s: a for s, a, n in SHOTS}
LEN = {s: n for s, a, n in SHOTS}
N = 7680
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
