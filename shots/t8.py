"""Trump procedural film shot t8."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't8'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.55, 'note': 'nvidia deal'}), (18, 'glint', {'note': 'chip glint'}), (42, 'aura_flash', {'size': 0.55}), (70, 'hit', {'size': 0.55, 'note': 'I made the deal'})]
