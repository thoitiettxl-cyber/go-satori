"""Trump procedural film shot t24."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't24'
    n = 80
    EVENTS = [(0, 'silence', {'to': 10, 'note': 'final inhale'}), (16, 'hit', {'size': 0.5}), (38, 'aura_flash', {'size': 0.65, 'note': 'show aura'}), (70, 'hit', {'size': 0.7, 'note': 'I am the show'})]
