"""Trump procedural film shot t5."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't5'
    n = 80
    EVENTS = [(0, 'cloud_hole', {'size': 0.5, 'note': 'summit scale'}), (22, 'boot_plant', {}), (46, 'aura_flash', {'size': 0.45}), (72, 'hit', {'size': 0.45})]
