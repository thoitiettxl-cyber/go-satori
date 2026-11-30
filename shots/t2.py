"""Trump procedural film shot t2."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't2'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.5}), (20, 'seal_stamp', {}), (48, 'glint', {'size': 0.7}), (72, 'aura_flash', {'size': 0.5})]
