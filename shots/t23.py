"""Trump procedural film shot t23."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't23'
    n = 80
    EVENTS = [(0, 'boot_plant', {}), (18, 'swish', {'note': 'striker run'}), (38, 'kick', {'note': 'the striker'}), (58, 'hit', {'size': 0.6, 'note': 'impact'})]
