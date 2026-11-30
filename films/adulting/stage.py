"""Shared adulting motion-comic Shot implementation. Individual shots/a*.py provide ids, events and finish."""
from films.adulting.adultingkit import render_shot

class AdultingShot:
    n = 480
    finish = dict(bloom=0, grain=0, vig=0, ca=0, sat=1, soft=0, lift=0, shoulder=False)
    def setup(s):
        pass
    def frame(s, f):
        return render_shot(s.id, f)
