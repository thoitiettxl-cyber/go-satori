"""Trump procedural film shot t14."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't14'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.4}), (18, 'look_tick', {}), (40, 'aura_flash', {'size': 0.4}), (66, 'hit', {'size': 0.5, 'note': 'until I do not'})]
