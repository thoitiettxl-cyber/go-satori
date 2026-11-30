"""Trump procedural film shot t19."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't19'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.4}), (18, 'glint', {'note': 'mirror glint'}), (42, 'men_laugh', {}), (68, 'hit', {'size': 0.5, 'note': 'copy me badly'})]
