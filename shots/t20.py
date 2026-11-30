"""Trump procedural film shot t20."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't20'
    n = 80
    EVENTS = [(0, 'crowd_breath', {}), (18, 'point', {}), (36, 'crowd_laugh', {}), (64, 'hit', {'size': 0.5, 'note': 'great answer though'})]
