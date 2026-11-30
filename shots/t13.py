"""Trump procedural film shot t13."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't13'
    n = 80
    EVENTS = [(0, 'deck_boom', {'size': 0.45, 'note': 'war horizon'}), (24, 'step_rock', {}), (50, 'hit', {'size': 0.5}), (72, 'silence', {'to': 79, 'note': 'desert afterimage'})]
