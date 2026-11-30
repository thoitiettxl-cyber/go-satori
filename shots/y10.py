"""YouTube-channel procedural motion-comic shot y10."""
from films.channel.stage import ChannelShot

class Shot(ChannelShot):
    id = 'y10'
    n = 480
    EVENTS = [(0, 'title', {'size': 0.35, 'note': 'chapter card'}), (70, 'pop', {'size': 0.45, 'note': 'visual pop'}), (195, 'swish', {'size': 0.35, 'note': 'moving prop'}), (315, 'glint', {'size': 0.38, 'note': 'highlight'}), (430, 'ink', {'size': 0.3, 'note': 'closing accent'}), (465, 'silence', {'to': 475, 'note': 'chapter tail'})]
