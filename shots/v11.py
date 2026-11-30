"""Adulting procedural motion-comic shot v11."""
from films.adulting.stage import AdultingShot

class Shot(AdultingShot):
    id = 'v11'
    n = 480
    EVENTS = [(0, 'title', {'size': 0.35, 'note': 'chapter card'}), (70, 'pop', {'size': 0.45, 'note': 'speech pop'}), (195, 'swish', {'size': 0.35, 'note': 'gesture'}), (315, 'glint', {'size': 0.38, 'note': 'icon glint'}), (430, 'ink', {'size': 0.3, 'note': 'closing accent'}), (466, 'silence', {'to': 479, 'note': 'chapter tail'})]
