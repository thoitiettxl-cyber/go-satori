"""k2 FIRST EXCHANGE (medium, low angle).  8 A dashes in, 10 punch caught on B's forearm (block, ring), 20 B's roundhouse, A ducks under it (whiff),
40 B's fist in A's stomach (impact frame, hit-stop 40-42), 60 A's backfist snaps B's head round."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k2'; n = 80
    cfg = dict(
        AK=[(0, 'guard', 'io'), (6, 'guard', 'in'), (8, 'lunge', 'out'), (9, 'punch_wind', 'in'), (10, 'punch_hit', 'hold'), (13, 'punch_follow', 'io'), (17, 'guard', 'io'), (19, 'duck', 'in'), (21, 'duck', 'hold'), (24, 'crouch', 'io'),
            (30, 'guard', 'io'), (38, 'guard', 'in'), (40, 'hit_gut', 'hold'), (43, 'hit_gut', 'out'), (48, 'stagger', 'io'), (54, 'guard', 'io'), (57, 'punch_wind', 'in'), (60, 'backfist', 'hold'), (63, 'backfist', 'out'), (68, 'guard', 'io'), (79, 'guard', 'hold')],
        BK=[(0, 'stance_vegeta', 'io'), (8, 'guard', 'in'), (10, 'block_high', 'hold'), (13, 'block_high', 'io'), (16, 'kick_wind', 'in'), (20, 'kick', 'hold'), (23, 'kick', 'io'), (26, 'guard', 'io'),
            (36, 'guard', 'in'), (37, 'punch_wind', 'in'), (40, 'punch_hit', 'hold'), (43, 'punch_follow', 'io'), (48, 'guard', 'io'), (57, 'guard', 'io'), (60, 'hit_head', 'hold'), (63, 'hit_head', 'out'), (68, 'stagger', 'io'), (74, 'guard', 'io'), (79, 'guard', 'hold')],
        AX=[(0, -1.45, 'io'), (6, -1.45, 'in'), (9, -.62, 'out'), (16, -.62, 'io'), (19, -.88, 'out'), (26, -.62, 'io'), (40, -.62, 'hold'), (44, -.95, 'out'), (50, -.95, 'io'), (56, -.62, 'io'), (60, -.55, 'hold'), (64, -.70, 'io'), (79, -.8, 'io')],
        BX=[(0, .95, 'io'), (10, .62, 'hold'), (13, .70, 'io'), (26, .62, 'io'), (36, .62, 'in'), (40, .45, 'hold'), (48, .62, 'io'), (57, .62, 'io'), (60, .50, 'hold'), (64, .85, 'out'), (68, 1.0, 'io'), (79, 1.0, 'io')],
        HIT=[(10, 12, 'A', 'R', 'forearmL', 'fist', .01, .5), (40, 42, 'B', 'R', 'stomach', 'fist', .03, .8), (60, 62, 'A', 'R', 'cheekL', 'back', .02, .6)],
        STOP=[(40, 42)], SMEAR={10: ('A', 'armR'), 20: ('B', 'legR'), 40: ('B', 'armR'), 60: ('A', 'armR')},
        RINGS=[(10, 'A', 'R', (1, 0, 0), .8, 'base'), (40, 'B', 'R', (-1, 0, .3), 1.1, 'base'), (60, 'A', 'R', (1, 0, 0), .9, 'base')], IMPACT={40: (1, 'B', 'R', '#ff7a3c')},
        EA=[(0, 'determined'), (36, 'grit'), (50, 'determined'), (57, 'scream_b'), (64, 'determined')], EB=[(0, 'pride'), (16, 'scorn'), (36, 'shout'), (46, 'smile'), (60, 'pain'), (68, 'fire')],
        CAM=dict(az=[(0, -30., 'io'), (10, -24., 'io'), (20, -12., 'io'), (38, -4., 'io'), (40, 6., 'io'), (50, 14., 'io'), (60, 22., 'io'), (79, 30., 'io')], d=[(0, 4.6, 'io'), (10, 4.0, 'io'), (40, 3.4, 'io'), (60, 3.6, 'io'), (79, 4.2, 'io')],
                 ez=[(0, -.5, 'io'), (40, -.7, 'io'), (79, -.3, 'io')], focal=[(0, 1500., 'hold')]),
        SHAKE=[(8, 6), (10, 14), (20, 9), (40, 26), (60, 16)], DUSTS=[(8, -1.0, 3.6, 15)])
    EVENTS = [(0, 'ambience', dict(note='arena wind, crowd')), (8, 'boot_plant', dict(size=.6, note='A dashes in')), (10, 'block', dict(size=1.0, note='punch caught on a forearm, ring')),
              (20, 'whiff', dict(size=.8, note='roundhouse over the ducked head')), (40, 'hit', dict(size=1.4, note='fist in the stomach: impact frame, hit-stop')), (60, 'hit', dict(size=1.1, note='backfist'))]
