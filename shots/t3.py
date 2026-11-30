"""Trump procedural film shot t3."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't3'
    n = 80
    EVENTS = [(0, 'step_rock', {}), (16, 'swish', {'note': 'golf swing'}), (28, 'sticker_pop', {'note': 'ball launch'}), (55, 'glint', {})]
