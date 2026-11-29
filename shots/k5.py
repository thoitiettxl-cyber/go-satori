"""k5 GATHERING (close, low, push-in).  Dead stillness while A's power rises: 12 aura, 60 A's scream, 66 crouch, 76 lunge: he leaves the frame into k6."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k5'; n = 80
    cfg = dict(
        AK=[(0, 'guard', 'io'), (10, 'power', 'io'), (60, 'power', 'io'), (66, 'crouch', 'io'), (72, 'crouch', 'in'), (76, 'lunge', 'out'), (79, 'lunge', 'hold')],
        BK=[(0, 'guard', 'io'), (79, 'guard', 'hold')],
        AX=[(0, -1.45, 'hold'), (72, -1.45, 'in'), (79, -1.2, 'io')], BX=[(0, 1.55, 'hold')], AURA=12,
        EA=[(0, 'serious'), (30, 'determined'), (56, 'scream_b'), (68, 'grit')], EB=[(0, 'pride'), (40, 'shock'), (60, 'fire')],
        CAM=dict(az=[(0, -34., 'io'), (79, -16., 'io')], d=[(0, 4.2, 'io'), (79, 2.9, 'io')], ez=[(0, -1.1, 'io'), (79, -.6, 'io')], focal=[(0, 1750., 'hold')], mz=[(0, 1.15, 'io'), (79, 1.2, 'io')], dx=[(0, .35, 'io'), (79, .0, 'io')], roll=.05),
        SHAKE=[(56, 12), (76, 10)], DUSTS=[(76, -1.4, 3.0, 12)])
    EVENTS = [(0, 'ambience', dict(note='wind, crowd hush')), (12, 'aura_flash', dict(size=.9, note='A aura ignites')), (60, 'aura_flash', dict(size=1.0, note='power peak')), (76, 'launch', dict(size=.9, note='A leaves the frame'))]
