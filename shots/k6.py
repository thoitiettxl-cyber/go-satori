"""k6 THE BLOW (low angle).  0-19 held breath, 20 A crosses the ring in 6 frames, 30 THE UPPERCUT: impact frame 30, hit-stop 30-32, B flung back 33-45, lands 46 (dust, grit); 60 B up on one knee."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k6'; n = 80
    cfg = dict(
        AK=[(0, 'lunge', 'io'), (3, 'guard', 'io'), (20, 'guard', 'in'), (21, 'lunge', 'out'), (24, 'crouch', 'io'), (27, 'punch_wind', 'in'), (30, 'uppercut', 'hold'), (33, 'uppercut', 'out'), (40, 'guard', 'io'), (79, 'guard', 'hold')],
        BK=[(0, 'guard', 'io'), (22, 'guard', 'io'), (25, 'block_high', 'in'), (27, 'guard', 'io'), (30, 'hit_up', 'hold'), (33, 'hit_up', 'out'), (38, 'thrown', 'io'), (45, 'tumble', 'in'), (46, 'land', 'hold'), (52, 'land', 'io'), (60, 'stagger', 'io'), (68, 'guard', 'io'), (79, 'guard', 'hold')],
        AX=[(0, -1.2, 'io'), (3, -1.45, 'io'), (20, -1.45, 'in'), (26, -.55, 'out'), (30, -.50, 'hold'), (40, -.70, 'io'), (79, -.80, 'io')],
        BX=[(0, 1.55, 'io'), (20, .95, 'io'), (26, .62, 'io'), (30, .55, 'hold'), (33, .70, 'out'), (46, 3.10, 'hold'), (52, 3.0, 'io'), (79, 2.7, 'io')],
        BZ=[(0, 0., 'hold'), (32, 0., 'in'), (38, .85, 'out'), (46, 0., 'hold')],
        HIT=[(30, 30, 'A', 'R', 'chin', 'fist', .03, .8)], ONES=[(20, 32), (44, 48)], STOP=[(30, 32)], SMEAR={30: ('A', 'armR')}, TAILS=[(33, 40, (260, -40))],
        RINGS=[(30, 'A', 'R', (.3, 0, .7), 1.3, 'gold')], IMPACT={30: (3, 'A', 'R', '#ffb01e')}, DUSTS=[(46, 3.1, 6.5, 22), (21, -1.4, 4.0, 14)], GRIT=[(46, 3.1)], LOOSE=dict(B=30),
        EA=[(0, 'grit'), (27, 'scream_b'), (33, 'grit'), (60, 'determined')], EB=[(0, 'pride'), (25, 'shock'), (50, 'pain'), (64, 'fire')],
        CAM=dict(az=[(0, -22., 'io'), (20, -16., 'io'), (26, -4., 'io'), (29, 18., 'io'), (31, 20., 'io'), (46, 8., 'io'), (79, 0., 'io')], d=[(0, 4.4, 'io'), (24, 3.8, 'io'), (30, 2.7, 'io'), (46, 5.2, 'io'), (79, 5.6, 'io')],
                 ez=[(0, -.9, 'io'), (30, -.55, 'io'), (46, .1, 'io'), (79, .5, 'io')], focal=[(0, 1500., 'hold')], roll=.05),
        SHAKE=[(21, 8), (30, 38), (46, 18)])
    EVENTS = [(0, 'ambience', dict(note='held breath')), (21, 'launch', dict(size=.9, note='A crosses the ring')), (30, 'hit', dict(size=1.8, note='THE uppercut: impact frame, hit-stop')), (33, 'whoosh', dict(size=.8, note='B flung back')),
              (46, 'crater', dict(size=1.1, note='B lands, dust ring'))]
