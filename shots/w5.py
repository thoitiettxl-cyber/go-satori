"""White House procedural documentary shot w5."""
from films.whitehouse.stage import WhiteHouseShot

class Shot(WhiteHouseShot):
    id = 'w5'
    n = 240
    EVENTS = [(0, 'hit', {'size': 0.35, 'note': 'chapter accent'}), (58, 'glint', {'size': 0.5}), (118, 'aura_flash', {'size': 0.35}), (178, 'boot_plant', {'size': 0.55}), (228, 'silence', {'to': 239, 'note': 'chapter tail'})]
