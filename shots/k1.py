"""k1 STANDOFF (wide, high).  0-50 both stand on the ring, breathing, the camera cranes down; 54 they crouch; 66 both launch; 72-79 they lunge into the middle (the clash is the next shot)."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k1'; n = 80; finish = dict(bloom=.28, vig=.18, halation='#ffe6b0', sat=1.3)
    cfg = dict(
        AK=[(0, 'stance_goku', 'io'), (50, 'stance_goku', 'io'), (56, 'crouch', 'io'), (64, 'crouch', 'in'), (68, 'launch', 'out'), (74, 'lunge', 'io'), (79, 'lunge', 'hold')],
        BK=[(0, 'stance_vegeta', 'io'), (52, 'stance_vegeta', 'io'), (58, 'crouch', 'io'), (66, 'crouch', 'in'), (70, 'launch', 'out'), (75, 'lunge', 'io'), (79, 'lunge', 'hold')],
        AX=[(0, -2.8, 'io'), (60, -2.7, 'in'), (68, -2.4, 'in'), (79, -.9, 'io')], BX=[(0, 2.8, 'io'), (62, 2.7, 'in'), (70, 2.4, 'in'), (79, .9, 'io')],
        EA=[(0, 'serene'), (30, 'determined'), (66, 'grit')], EB=[(0, 'pride'), (30, 'scorn'), (66, 'shout')],
        CAM=dict(az=[(0, -32., 'io'), (79, -8., 'io')], d=[(0, 7.6, 'io'), (60, 6.4, 'io'), (79, 5.8, 'io')], ez=[(0, 2.4, 'io'), (79, .9, 'io')], focal=[(0, 1500., 'hold')], roll=.025),
        SHAKE=[(70, 8)], DUSTS=[(66, -2.5, 3.0, 12), (68, 2.5, 3.0, 12)])
    EVENTS = [(0, 'ambience', dict(note='arena wind, crowd')), (66, 'boot_plant', dict(size=.7, note='both push off')), (70, 'whoosh', dict(size=.8, note='both launch'))]
