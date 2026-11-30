"""Trump procedural film shot t18."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't18'
    n = 80
    EVENTS = [(0, 'silence', {'to': 10, 'note': 'hands solo'}), (16, 'point', {}), (34, 'look_tick', {}), (58, 'hit', {'size': 0.45})]
