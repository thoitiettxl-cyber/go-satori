"""Shared YouTube-channel motion-comic Shot implementation. Individual shots/y*.py provide ids and literal events."""
from films.channel.channelkit import render_shot

class ChannelShot:
    n = 480
    finish = dict(bloom=0, grain=0, vig=0, ca=0, sat=1, soft=0, lift=0, shoulder=False)
    def setup(s):
        pass
    def frame(s, f):
        return render_shot(s.id, f)
