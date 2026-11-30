"""Trump procedural film shot t6."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't6'
    n = 80
    EVENTS = [(0, 'paper_room', {}), (16, 'seal_stamp', {}), (38, 'point', {}), (64, 'hit', {'size': 0.45, 'note': 'deal lands'})]
