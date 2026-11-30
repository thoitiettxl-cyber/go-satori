"""Son Goku bare-chested, full-body 3/4 (not in the film's default path): refs/goku/bare34.jpg.
Built from the hand-read chars/d2/goku_stand34.py shapes (shifted onto this model sheet), with the gi top replaced by the bare torso and
the arms split at the elbow so db.sheet2d.Puppet.fit can drive a Kamehameha from the hero3 skeleton.  Units = reference height, y down."""
import copy
from chars.d2 import goku_stand34 as ST
from db.sheet2d import ell

REF = 'refs/goku/bare34.jpg'
PAL = dict(ST.PAL, skin=('#feb689', '#d16e48'), hair=('#17161c', '#0d0c11', '#56688f'), gi=('#fe6714', '#b6380b'), blue=('#15368d', '#142e75'))
LIGHT = (-.6, -.8)
FEET = (ST.FEET[0] + .13, ST.FEET[1]); HEIGHT = ST.HEIGHT
DX = .13


def X(P): return [(x + DX, y) for x, y in P]


def part(d):
    d = copy.deepcopy(d)
    for k in ('p',):
        d[k] = X(d[k])
    for k in ('shp', 'hi', 'lines'):
        if k in d: d[k] = [X(q) for q in d[k]]
    return d


# Richer rig than the still sheet: anatomical L/R (the model faces screen right, so the viewer-left arm is his right).
BONES = dict(pelvis=(None, (.310, .405)), chest=('pelvis', (.312, .305)), head=('chest', (.302, .205)),
             uarmR=('chest', (.220, .248)), farmR=('uarmR', (.202, .358)), handR=('farmR', (.198, .455)),
             uarmL=('chest', (.405, .248)), farmL=('uarmL', (.432, .358)), handL=('farmL', (.430, .455)),
             thighR=('pelvis', (.265, .425)), shinR=('thighR', (.235, .655)), footR=('shinR', (.220, .820)),
             thighL=('pelvis', (.360, .425)), shinL=('thighL', (.390, .655)), footL=('shinL', (.420, .820)))
HERO3 = dict(pelvis='pelvis', chest='chest', head='neck',
             uarmL='shL', farmL='elL', handL='wrL', uarmR='shR', farmR='elR', handR='wrR',
             thighL='hpL', shinL='knL', footL='anL', thighR='hpR', shinR='knR', footR='anR')
# no HEIGHT_3D override: one spec HEIGHT unit is the figure's full height, so the puppet keeps the hero3 pixel height

# Bare torso, read on the 3/4 sheet: broad chest, tapering waist, hard shadow planes on the viewer-right side and under the pecs.
TORSO = [(.252, .205), (.282, .182), (.350, .180), (.388, .205), (.425, .232), (.428, .282), (.392, .302), (.386, .388), (.356, .426),
         (.270, .426), (.238, .388), (.226, .302), (.196, .282), (.202, .232)]
TORSOSH = [[(.360, .225), (.425, .235), (.428, .282), (.392, .302), (.380, .302), (.372, .240)],
           [(.348, .318), (.376, .318), (.368, .392), (.352, .416), (.342, .372)],
           [(.240, .330), (.270, .352), (.268, .410), (.246, .388)],
           [(.282, .298), (.326, .303), (.318, .318), (.286, .315)],
           [(.336, .296), (.374, .292), (.368, .314), (.340, .318)]]
TORSOL = [[(.274, .225), (.305, .238), (.342, .224)], [(.315, .245), (.315, .365)],
          [(.286, .326), (.330, .328)], [(.284, .354), (.330, .356)], [(.286, .382), (.326, .384)],
          [(.245, .285), (.270, .302)], [(.382, .286), (.360, .304)]]
NIPPLE = [ell((.277, .292), .005, .004), ell((.365, .289), .005, .004)]

# Muscular bare arms, split at the elbow.  R is the viewer-left arm, L the viewer-right one (the sheet faces right).
UARMR = [(.205, .230), (.236, .238), (.246, .282), (.232, .350), (.196, .358), (.176, .312), (.176, .258)]
FARMR = [(.194, .346), (.230, .344), (.228, .394), (.216, .456), (.176, .456), (.164, .410), (.168, .364)]
UARML = [(.394, .238), (.426, .230), (.452, .258), (.456, .318), (.432, .358), (.400, .346), (.388, .292)]
FARML = [(.426, .344), (.456, .338), (.466, .392), (.456, .456), (.416, .456), (.406, .404), (.404, .364)]
ARMSH_R = [[(.222, .242), (.246, .282), (.232, .350), (.218, .350), (.228, .292)], [(206/1000, .350), (.228, .346), (.228, .394), (.216, .456), (.204, .456), (.214, .392)]]
ARMSH_L = [[(.424, .236), (.452, .258), (.456, .318), (.432, .358), (.424, .310)], [(436/1000, .344), (.456, .338), (.466, .392), (.456, .456), (.442, .456), (.450, .390)]]
ARMLINES_R = [[(.184, .300), (.205, .312), (.230, .302)], [(.176, .372), (.196, .382), (.222, .374)], [(.190, .250), (.204, .282)]]
ARMLINES_L = [[(.402, .298), (.424, .310), (.450, .300)], [(.410, .374), (.432, .382), (.456, .372)], [(.424, .246), (.434, .282)]]


# Baggy trousers split at the knee.  At rest the overlaps read as one pair of pants; in a pose each piece follows its bone
# (the price of a flat cutout: cloth folds do not bend, they rotate with the piece).
PANTTR = [(.240, .395), (.318, .395), (.318, .520), (.304, .675), (.204, .675), (.198, .545)]
PANTSR = [(.204, .635), (.304, .635), (.292, .805), (.222, .822), (.190, .790), (.194, .690)]
PANTTL = [(.312, .395), (.385, .395), (.406, .525), (.432, .670), (.338, .680), (.310, .545)]
PANTSL = [(.338, .640), (.432, .635), (.474, .765), (.430, .815), (.390, .826), (.368, .780), (.334, .700)]
PANTSHR = [[(.270, .410), (.318, .420), (.304, .670), (.274, .665), (.288, .520)], [(.214, .650), (.252, .650), (.240, .810), (.220, .812)]]
PANTSHL = [[(.340, .410), (.385, .405), (.406, .525), (.410, .640), (.372, .650), (.350, .520)], [(.392, .650), (.432, .645), (.474, .765), (.430, .810)]]
PANTLR = [[(.215, .520), (.252, .565), (.282, .520)], [(.205, .745), (.246, .725), (.286, .742)], [(.220, .810), (.268, .800)]]
PANTLL = [[(.330, .525), (.370, .570), (.404, .535)], [(.352, .730), (.398, .720), (.444, .745)], [(.392, .812), (.432, .802)]]


def leg_parts():
    return [dict(n='pantthighR', b='thighR', c='gi', p=PANTTR, sh=0, shp=PANTSHR[:1], shk='all', lines=PANTLR[:1], ink=0, g='legR'),
            dict(n='pantshinR', b='shinR', c='gi', p=PANTSR, sh=0, shp=PANTSHR[1:], shk='all', lines=PANTLR[1:], ink=0, g='legR'),
            dict(n='pantthighL', b='thighL', c='gi', p=PANTTL, sh=0, shp=PANTSHL[:1], shk='all', lines=PANTLL[:1], ink=0, g='legL'),
            dict(n='pantshinL', b='shinL', c='gi', p=PANTSL, sh=0, shp=PANTSHL[1:], shk='all', lines=PANTLL[1:], ink=0, g='legL')]


def muscle_parts():
    return [
        dict(n='uarmR', b='uarmR', c='skin', p=UARMR, sh=0, shp=[ARMSH_R[0]], shk='all', lines=ARMLINES_R[:1] + ARMLINES_R[2:], ink=0, g='armR'),
        dict(n='farmR', b='farmR', c='skin', p=FARMR, sh=0, shp=[ARMSH_R[1]], shk='all', lines=ARMLINES_R[1:2], ink=0, g='armR'),
        dict(n='uarmL', b='uarmL', c='skin', p=UARML, sh=0, shp=[ARMSH_L[0]], shk='all', lines=ARMLINES_L[:1] + ARMLINES_L[2:], ink=0, g='armL'),
        dict(n='farmL', b='farmL', c='skin', p=FARML, sh=0, shp=[ARMSH_L[1]], shk='all', lines=ARMLINES_L[1:2], ink=0, g='armL'),
        dict(n='torso', b='chest', c='skin', p=TORSO, sh=0, shp=TORSOSH, shk='all', lines=TORSOL, g='torso'),
        dict(n='nipR', b='chest', c='nose', p=NIPPLE[0], sh=0, ink=0, g='torso'), dict(n='nipL', b='chest', c='nose', p=NIPPLE[1], sh=0, ink=0, g='torso')]


def convert():
    out = []; arms = muscle_parts(); inserted = False
    skip = {'sleeveL', 'sleeveR', 'git', 'vneck', 'armL', 'armR', 'pants'}
    for q0 in ST.PARTS:
        n = q0['n']
        if n in skip:
            if n == 'armR' and not inserted: out.extend(arms); inserted = True
            if n == 'pants': out.extend(leg_parts())
            continue
        q = part(q0); b = q['b']
        if n.endswith('L') and n[:-1] in ('band', 'fist', 'boot', 'sole', 'trim'): q['n'] = n = n[:-1] + 'R'      # the still sheet's screen left is anatomical right
        elif n.endswith('R') and n[:-1] in ('band', 'fist', 'boot', 'sole', 'trim'): q['n'] = n = n[:-1] + 'L'
        # viewer-left parts of the still sheet are the character's right; boots follow the foot end of the richer leg chain
        mp = dict(uarmL='uarmR', handL='handR', uarmR='uarmL', handR='handL', legL='footR', legR='footL')
        q['b'] = mp.get(b, b)
        if n.startswith(('band', 'fist')): q['g'] = 'arm' + n[-1]
        if n == 'neck': q['g'] = 'torso'
        out.append(q)
    if not inserted: out[:1] = arms + out[:1]
    return out


PARTS = convert()
POSES = dict(kame=dict(chest=(-8,), uarmR=(35,), farmR=(70,), uarmL=(-35,), farmL=(-70,), head=(4,)))
