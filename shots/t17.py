"""Trump procedural film shot t17."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't17'
    n = 80
    EVENTS = [(0, 'aura_flash', {'size': 0.6, 'note': 'curtain rises'}), (18, 'crowd_breath', {}), (42, 'crowd_laugh', {}), (70, 'hit', {'size': 0.5, 'note': 'crowd line'})]
