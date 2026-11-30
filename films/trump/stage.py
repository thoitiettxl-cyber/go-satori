"""Shared Trump film Shot implementation. Individual shots/t*.py provide ids, events and finish."""
from films.trump.trumpkit import render_shot

class TrumpShot:
    n = 80
    finish = dict(bloom=.26, bloom_thr=.72, grain=.018, vig=.20, ca=1.1, sat=1.04, soft=.12)
    def setup(s):
        pass
    def frame(s, f):
        return render_shot(s.id, f)
