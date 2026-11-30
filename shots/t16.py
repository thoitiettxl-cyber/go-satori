"""Trump procedural film shot t16."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't16'
    n = 80
    EVENTS = [(0, 'paper_room', {}), (18, 'silence', {'to': 42, 'note': 'veteran question'}), (45, 'hit', {'size': 0.45, 'note': 'I do not know'}), (68, 'huff', {})]
