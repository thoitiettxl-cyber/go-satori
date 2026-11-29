"""k4 THE THROW (high angle).  10 B's fist, A slips it (whiff); 20 B's second fist, A catches the wrist (grab); 30 A heaves, B is swung over A (z arc) and flung away 34-46;
48 B lands in a dust ring and skids, 60 B back up to guard, A waits."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k4'; n = 80; finish = dict(bloom=.28, vig=.18, halation='#ffe6b0', sat=1.45)
    cfg = dict(
        AK=[(0, 'guard', 'io'), (8, 'guard', 'in'), (10, 'slip', 'hold'), (14, 'guard', 'io'), (18, 'guard', 'in'), (20, 'shove', 'hold'), (28, 'shove', 'io'), (32, 'shove', 'io'), (36, 'shove', 'hold'), (40, 'punch_follow', 'io'), (50, 'guard', 'io'), (79, 'guard', 'hold')],
        BK=[(0, 'stance_vegeta', 'io'), (8, 'punch_wind', 'in'), (10, 'punch_hit', 'hold'), (13, 'punch_follow', 'io'), (16, 'guard', 'io'), (18, 'punch_wind', 'in'), (20, 'punch_hit', 'hold'), (30, 'punch_hit', 'io'), (34, 'thrown', 'in'), (46, 'tumble', 'in'), (48, 'land', 'hold'), (54, 'land', 'io'), (62, 'stagger', 'io'), (70, 'guard', 'io'), (79, 'guard', 'hold')],
        AX=[(0, -.9, 'io'), (20, -.75, 'io'), (30, -.7, 'hold'), (40, -.55, 'io'), (79, -.8, 'io')],
        BX=[(0, .9, 'io'), (10, .45, 'hold'), (13, .8, 'io'), (20, .50, 'hold'), (32, .50, 'hold'), (36, .0, 'io'), (46, 2.6, 'out'), (48, 3.1, 'hold'), (54, 3.0, 'io'), (79, 2.7, 'io')],
        BZ=[(0, 0., 'hold'), (32, 0., 'in'), (38, 1.5, 'io'), (46, .6, 'in'), (48, 0., 'hold')],
        HIT=[(20, 34, 'A', 'L', 'wristR', 'cup', 0., 1.)], ONES=[(8, 12), (18, 24), (30, 50)], STOP=[(20, 22)], TAILS=[(36, 46, (300, -60))],
        SMEAR={10: ('B', 'armR'), 20: ('B', 'armR')}, DUSTS=[(48, 3.1, 6.5, 22)], GRIT=[(48, 3.1)], RINGS=[(20, 'B', 'R', (1, 0, 0), .8, 'base')],
        EA=[(0, 'determined'), (30, 'grit'), (40, 'scream_b'), (46, 'determined')], EB=[(0, 'pride'), (10, 'shout'), (20, 'shout'), (34, 'shock'), (48, 'pain'), (66, 'fire')],
        CAM=dict(az=[(0, -12., 'io'), (20, 6., 'io'), (30, 20., 'io'), (46, 30., 'io'), (79, 48., 'io')], d=[(0, 4.2, 'io'), (20, 3.6, 'io'), (36, 4.4, 'io'), (48, 5.0, 'io'), (79, 5.4, 'io')],
                 ez=[(0, 2.2, 'io'), (30, 2.0, 'io'), (79, 1.8, 'io')], focal=[(0, 1450., 'hold')], mz=[(0, .8, 'hold')], dx=[(0, 0., 'io'), (40, .3, 'io'), (48, .6, 'io'), (79, .5, 'io')], roll=.07),
        SHAKE=[(10, 6), (20, 14), (34, 16), (48, 20)])
    EVENTS = [(0, 'ambience', dict(note='arena wind, crowd')), (10, 'whiff', dict(size=.8, note='fist past the slipped head')), (20, 'block', dict(size=.9, note='wrist caught in A hand')),
              (34, 'launch', dict(size=.9, note='B flung')), (48, 'crater', dict(size=1.1, note='B lands, dust ring'))]
