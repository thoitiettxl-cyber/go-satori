"""Trump procedural film shot t9."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't9'
    n = 80
    EVENTS = [(0, 'hit', {'size': 0.45, 'note': 'election strike'}), (20, 'sheet_slaps', {}), (44, 'aura_flash', {'size': 0.35}), (70, 'hit', {'size': 0.45})]
