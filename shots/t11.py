"""Trump procedural film shot t11."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't11'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.65, 'note': 'counterpunch'}), (18, 'sheet_slaps', {}), (38, 'point', {'note': 'accusing arm'}), (62, 'hit', {'size': 0.55, 'note': 'fake so fake'})]
