"""Picture style switch for the characters.  Default '' = the film as it was cut (nothing changes).

    from db import style; style.set('toei')      # opt in: Toei/Toriyama cel rules for hero3 figures and the Goku head lane

'toei' (see look/toei/RUBRIC.md):
  colour   one base + one hard shadow per material; no highlight, deep or gloss tones on skin and cloth; no gradients on skin or hair
  shadow   designed shapes: normals smoothed over big masses (a stand-in for hand-edited normals), small islands removed
  ink      thick outer contour, thin inner lines (ratio >= 2), near-black ink; fewer fold and muscle lines
  hair     flat black clumps + one blue highlight wedge each; no root tongues, no mid facets, no interior strokes
  body     model-sheet proportions per character (BODY below): taller in heads, broader shoulders, bigger hands; costume tweaks (SPEC)
  hair     Goku: the TOEI clump set fanned to the picture plane; Vegeta: TOEI flame of 7 tall spikes with a sharp M hairline
  face     bigger angular eyes, heavy lids, small pupils, broader jaw (Goku); scowl, one shadow plane (Vegeta)

'd2' (see db/d2fig.py): hero3 figures that have a 2-D model-sheet spec (chars/d2/) are drawn as that 2-D puppet, posed by the 3-D skeleton each frame.
Any style other than '' keeps its character caches apart: key() below.
"""
NAME = ''

BODY = dict(goku=dict(heads=7.35, sw=.140, hand=.124, limb=1.07, armm=1.14, chest=1.08, waist=.96, neck=1.28),
            vegeta=dict(heads=6.9, sw=.134, hand=.124, limb=1.12, armm=1.12, chest=1.10, waist=.96, neck=1.16))
SPEC = dict(vegeta=dict(cloth='suitn', pads=True))                                                      # navy suit, gold shoulder pads (refs/vegeta/turnaround.jpg)


def set(name=''):
    global NAME
    NAME = name or ''


def toei(): return NAME == 'toei'


def d2(): return NAME == 'd2'


def key(p):
    """cache path of a drawn CHARACTER layer under the current style: unchanged for the film as cut, '<stem>.<style><ext>' otherwise,
    so a preview never writes its figures under the film's cache keys (Devin Review on PR #2)"""
    if not NAME: return p
    import os
    s, e = os.path.splitext(p); return f'{s}.{NAME}{e}'
