"""Trump procedural film shot t10."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't10'
    n = 80
    EVENTS = [(0, 'crowd_breath', {}), (18, 'crowd_laugh', {'size': 0.8}), (42, 'boot_plant', {}), (68, 'hit', {'size': 0.5})]
