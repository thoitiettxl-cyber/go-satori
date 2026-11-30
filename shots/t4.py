"""Trump procedural film shot t4."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't4'
    n = 80
    EVENTS = [(0, 'silence', {'to': 12, 'note': 'pressure beat'}), (14, 'glint', {}), (38, 'huff', {}), (68, 'hit', {'size': 0.5, 'note': 'punchline pressure'})]
