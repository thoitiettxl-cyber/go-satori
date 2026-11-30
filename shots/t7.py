"""Trump procedural film shot t7."""
from films.trump.stage import TrumpShot

class Shot(TrumpShot):
    id = 't7'
    n = 80
    EVENTS = [(0, 'white', {'to': 5, 'note': 'quote card'}), (12, 'paper_room', {}), (38, 'seal_stamp', {}), (70, 'silence', {'to': 79, 'note': 'quote hold'})]
