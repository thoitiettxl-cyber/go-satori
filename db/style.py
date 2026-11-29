"""Picture style switch for the characters.  Default '' = the film as it was cut (nothing changes).

    from db import style; style.set('toei')      # opt in: Toei/Toriyama cel rules for hero3 figures and the Goku head lane

'toei' (spike, see qa/char_lab/RUBRIC.md):
  colour   one base + one hard shadow per material; no highlight, deep or gloss tones on skin and cloth; no gradients on skin or hair
  shadow   designed shapes: normals smoothed over big masses (a stand-in for hand-edited normals), small islands removed
  ink      thick outer contour, thin inner lines (ratio >= 2), near-black ink; fewer fold and muscle lines
  hair     flat black clump + one blue highlight wedge; no root tongues, no mid facets
  body     model-sheet proportions per character (BODY below): taller in heads, broader shoulders, bigger hands
"""
NAME = ''

BODY = dict(goku=dict(heads=7.35, sw=.140, hand=.124, limb=1.07, armm=1.14, chest=1.08, waist=.96))          # a thicker neck (neck=) covers the lane's face: the neck SDF is drawn in front of the head


def set(name=''):
    global NAME
    NAME = name or ''


def toei(): return NAME == 'toei'
