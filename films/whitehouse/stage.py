"""Shared WhiteHouse film Shot implementation. Individual shots/w*.py provide ids, events and finish."""
from films.whitehouse.whitehousekit import render_shot

class WhiteHouseShot:
    n = 240
    finish = dict(bloom=.24, bloom_thr=.72, grain=.016, vig=.18, ca=1.0, sat=1.0, soft=.12)
    def setup(s):
        pass
    def frame(s, f):
        return render_shot(s.id, f)
