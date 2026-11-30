"""Trump procedural film shot t1."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't1'
    n = 80
    EVENTS = [(0, 'light', {'note': 'golden reveal'}), (18, 'boot_plant', {'size': 0.8}), (40, 'aura_flash', {'size': 0.5, 'note': 'intermission flash'}), (70, 'hit', {'size': 0.45})]
