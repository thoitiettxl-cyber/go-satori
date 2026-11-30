"""Trump procedural film shot t15."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't15'
    n = 80
    EVENTS = [(0, 'step_rock', {}), (18, 'point', {}), (40, 'boot_plant', {}), (68, 'hit', {'size': 0.45, 'note': 'border claim'})]
