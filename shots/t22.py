"""Trump procedural film shot t22."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't22'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.45, 'note': 'market card'}), (20, 'tick', {}), (44, 'glint', {}), (70, 'hit', {'size': 0.45, 'note': 'next act'})]
