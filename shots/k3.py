"""k3 EYE TO EYE (close, long lens).  Two faces in profile a hand apart, nothing moves but breath and the push-in (stillness before the storm).
0-56 hold, 44 A's look hardens, 60 both drop into power, 66 auras flare."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k3'; n = 80
    cfg = dict(
        AK=[(0, 'guard', 'io'), (58, 'guard', 'io'), (68, 'power', 'io'), (79, 'power', 'hold')], BK=[(0, 'guard', 'io'), (60, 'guard', 'io'), (69, 'power', 'io'), (79, 'power', 'hold')],
        AX=[(0, -.62, 'hold')], BX=[(0, .62, 'hold')], AURA=64,
        EA=[(0, 'serious'), (44, 'grit'), (66, 'scream_b')], EB=[(0, 'scorn'), (30, 'pride'), (50, 'shout'), (66, 'fire')],
        CAM=dict(az=[(0, -4., 'io'), (79, 8., 'io')], d=[(0, 4.6, 'io'), (60, 3.6, 'io'), (79, 3.3, 'io')], ez=[(0, .1, 'io'), (79, -.1, 'io')], focal=[(0, 2000., 'hold')], mz=[(0, 1.38, 'hold')], roll=.03),
        SHAKE=[(66, 9)])
    EVENTS = [(0, 'ambience', dict(note='crowd hush')), (66, 'aura_flash', dict(size=.9, note='both auras flare'))]
