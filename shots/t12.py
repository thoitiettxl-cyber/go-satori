"""Trump procedural film shot t12."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't12'
    n = 80
    EVENTS = [(0, 'silence', {'to': 14, 'note': 'poll snow'}), (20, 'look_tick', {}), (42, 'huff', {}), (68, 'hit', {'size': 0.45, 'note': 'comeback'})]
