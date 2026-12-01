"""vertical text arrangement — orphan/separator-aware wrapping.

The legacy balance wrap has a semantic rule that gives any trailing numeric
token its own line (designed for amounts like '$2B'); for attribution lines
ending in a year ('… Nov 2026') that produces a one-word orphan line.  The
vertical caption lane is narrower, so wrapping quality matters more here.

vwrap_text arranges verbatim words — never rewording, never reordering — by
evaluating every single break position and picking the most balanced pair
that fits, with a small penalty for lines that start with a separator
character.  Falls back to fewer-line/min-size behavior mirroring the legacy
_fit_wrapped_text contract so callers can treat it as a drop-in.

Pure arithmetic over font.measure — no media compute anywhere.
"""


def arrange_two(text, size, max_width):
    """best <=2-line arrangement at this size, or None if nothing fits."""
    from pb import font
    if font.measure(text, size) <= max_width:
        return [text]
    words = text.split(' ')
    if len(words) < 2:
        return None
    best = None
    for i in range(1, len(words)):
        l1 = ' '.join(words[:i])
        l2 = ' '.join(words[i:])
        w1 = font.measure(l1, size)
        w2 = font.measure(l2, size)
        if w1 > max_width or w2 > max_width:
            continue
        score = max(w1, w2)
        if l2[:1] in '/·—-':
            score += 15  # mild penalty: don't start a line on a separator
        if best is None or score < best[0]:
            best = (score, [l1, l2])
    return best[1] if best else None


def vwrap_text(text, size, max_width, max_lines=2, min_size=17):
    """(size, lines) mirroring tctq.render._fit_wrapped_text's contract."""
    while True:
        lines = arrange_two(text, size, max_width)
        if lines is not None and (len(lines) <= max_lines or size <= min_size):
            return size, lines
        if size <= min_size:
            # nothing fits even at min size: return the unwrapped line and let
            # the layout scan flag the overflow loudly (it measures real widths)
            return size, [text]
        size -= 1


def arrange_card(text, size, max_width):
    """black-card arrangement at this size: single line, else break at the
    sentence boundary when one exists, else balanced space wrap.
    None when nothing fits — caller shrinks and retries.  Shared by the card
    renderer and the layout scan so both measure the same arrangement."""
    from pb import font
    if font.measure(text, size) <= max_width:
        return [text]
    if '. ' in text:
        head, tail = text.split('. ', 1)
        cand = [head + '.', tail]
        if all(font.measure(p, size) <= max_width for p in cand):
            return cand
        return None
    return arrange_two(text, size, max_width)


def fit_card(text, size, max_width, min_size):
    """(size, lines) largest arrangement down to min_size; always returns."""
    sz = size
    while sz >= min_size:
        parts = arrange_card(text, sz, max_width)
        if parts:
            return sz, parts
        sz -= 2
    return min_size, [text]
