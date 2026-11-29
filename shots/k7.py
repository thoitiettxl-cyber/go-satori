"""k7 STILL STANDING (wide crane up).  B is on his feet, A has not moved; 40 they drop into power, both auras rise and the camera lifts away over the ring."""
from films.ring.duel import *

class Shot(Duel):
    id = 'k7'; n = 80; finish = dict(bloom=.28, vig=.18, halation='#ffe6b0', sat=1.3)
    cfg = dict(
        AK=[(0, 'guard', 'io'), (36, 'guard', 'io'), (46, 'power', 'io'), (79, 'power', 'hold')], BK=[(0, 'guard', 'io'), (40, 'guard', 'io'), (50, 'power', 'io'), (79, 'power', 'hold')],
        AX=[(0, -.8, 'io'), (50, -1.0, 'io'), (79, -1.4, 'io')], BX=[(0, 2.7, 'io'), (50, 2.6, 'io'), (79, 2.3, 'io')], AURA=44,
        EA=[(0, 'determined'), (46, 'rage')], EB=[(0, 'pain'), (30, 'fire'), (50, 'shout')],
        CAM=dict(az=[(0, -10., 'io'), (79, -34., 'io')], d=[(0, 5.4, 'io'), (79, 8.2, 'io')], ez=[(0, .4, 'io'), (79, 3.3, 'io')], focal=[(0, 1500., 'hold')], roll=.03),
        SHAKE=[(46, 9), (50, 9)])
    EVENTS = [(0, 'ambience', dict(note='wind, crowd swells')), (46, 'aura_flash', dict(size=1.0, note='both auras rise'))]
