"""Trump procedural film shot t21."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't21'
    n = 80
    EVENTS = [(0, 'silence', {'to': 10, 'note': 'succession'}), (16, 'look_tick', {}), (42, 'aura_flash', {'size': 0.35}), (70, 'hit', {'size': 0.4})]
