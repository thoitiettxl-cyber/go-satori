"""vertical layout contract — the owned 9:16 re-composition config.

Pure data + hashing; no pb imports, no media.  Every geometry decision for
the vertical re-composition lives here so that review, the static collision
scan (vertical/layout_scan.py) and the renderers all read one source of truth.

Coordinate system: 1080x1920 design px, y down.  Lanes (never overlapping):

  y    90- 200  TITLE lane — shot title/banner text
  y   240- 410  HOOK lane — first-screen overlay, frames 0-59 of ai001 only;
                reserved: nothing else may ever draw here in ai001
  y   430-1490  DIAGRAM zone — loop nodes/edges, document card, conv cast
  y  1520-1640  CAPTION lane — bottom evidentiary/caption lines, <=2 wrapped
  y  1670-1900  BÍP lane — the mascot robot strip, bottom-left anchored

YouTube Shorts player UI is not part of the video; the contract only
guarantees the video-internal disjointness the editorial lock requires
(overlay vs captions/attribution/BÍP/loop diagram).  Keeping critical text
inside x 100-980 / y 100-1670 additionally follows common Shorts safe-zone
practice (right action rail and bottom metadata sit outside those lanes);
this is documented as an assumption, not verified against the live player.
"""
import hashlib
import json

W, H = 1080, 1920

# --- lanes ----------------------------------------------------------------
TITLE = dict(y=168, max_w=940, center=540, size=40)
HOOK = dict(y0=240, y1=410, center=540, max_w=880, size=44,
            text='Lãi vay quanh bảy phẩy hai. Ai vay được gần bốn?',
            # hook words condensed from the locked first six voice lines, hand-broken
            # so the rate phrase and the question never split awkwardly
            lines=['Lãi vay quanh bảy phẩy hai.', 'Ai vay được gần bốn?'],
            pitch=1.38, panel_pad=30, panel_w_pad=90,
            window_frames=[0, 60],  # [inclusive, exclusive) == 0.0-2.0 s at 30 fps
            stroke_col=(0.95, 0.85, 0.30), panel_op=0.55)
CAPTION = dict(center=540, max_w=760, size=30, min_size=17, max_lines=2,
               baselines=[1560, 1616], col=(0.82, 0.82, 0.84))
BIP = dict(x=150, y=1868, sc=0.52)  # bottom-left mascot anchor (feet y)

# conservative text ink box around a baseline: cap top above, diacritics/dot below
TEXT_UP = 1.45   # cap height + tone marks above baseline, in units of size
TEXT_DOWN = 0.32  # descending dot/underline below baseline, in units of size

# --- circular_loop vertical geometry --------------------------------------
LOOP = dict(
    shell=dict(cx=540, cy=955, rx=200, ry=190, inner_rx=162, inner_ry=142),
    nodes=dict(
        nvidia=dict(x=540, y=468, label='NVIDIA', sub='CHIP SUPPLIER / INVESTOR'),
        lenders=dict(x=235, y=1395, label='LENDERS', sub='DEBT CAPITAL'),
        xai=dict(x=845, y=1395, label='xAI', sub='COMPUTE TENANT'),
    ),
    node_w=190, node_h=86,
    ring=dict(rx=360, ry=330),  # freeze/risk/question highlight ellipse radii
    gpu_rack=dict(dy=95, sc=0.5),
    label_size=18,
)

# --- document_card vertical geometry --------------------------------------
DOC = dict(x=96, y=470, w=888, h=920, seal_dx=92, seal_dy=100,
           big_dy=0.39, sub_dy=0.52, chart_dy=0.74, big_size=62, sub_size=26,
           footnote_inside=True)

# --- conv_db vertical geometry (framing 'wide' re-composed for 9:16) ------
CONV = dict(
    horizon=1050,
    linh=dict(x=240, y=1470, sc=6.0),
    boss=dict(x=820, y=1465, sc=6.2),
    bip=dict(x=540, y=1715, sc=0.95),
    laptop=dict(x=535, y=990, sc=1.3),
    window=dict(x=560, y=120, w=420, h=380),
    sign=dict(x=80, y=100),
    plant_x=95,
)

# --- black card vertical geometry ------------------------------------------
CARD = dict(center=540, max_w=900, size=86, min_size=40)

# --- per-shot vertical camera moves -----------------------------------------
# [z0, z1, cx, cy] in vertical design px; bounded-world clamp applies.
# Lateral drift is inherently small at zoom>1 (see vspace.cam2d), so variety
# comes mostly from vertical centering: upper (diagram core) vs lower (shell).
CAMS = {
    'h001': [1.0, 1.06, 540, 1050],
    'h002': [1.0, 1.05, 540, 1120],
    'h003': [1.0, 1.05, 540, 900],
    'h004': [1.06, 1.0, 540, 1050],
    'h005': [1.0, 1.06, 540, 1120],
    'h006': [1.0, 1.05, 540, 900],
    'h007': [1.06, 1.0, 540, 900],
    'h008': [1.0, 1.06, 540, 1050],
    'h009': [1.0, 1.05, 540, 1120],
    'h010': [1.06, 1.0, 540, 1050],
    'h011': [1.0, 1.06, 540, 1120],
    'h012': [1.0, 1.05, 540, 1050],
    'h013': [1.0, 1.05, 540, 900],
    'h014': [1.06, 1.0, 540, 1120],
    'h015': [1.0, 1.06, 540, 1050],
    'h016': [1.0, 1.05, 540, 1120],
    'h017': [1.06, 1.0, 540, 1050],
    # h018 black card: no camera (static card)
}

RENDER = dict(scale=1.0, crf=16, preset='medium', fps=30)

SELECTION = dict(
    pilot_id='housing-freeze-short-v4-probe',
    shot_ids=['h001', 'h002', 'h003', 'h004', 'h005', 'h006',
              'h007', 'h008', 'h009', 'h010', 'h011', 'h012',
              'h013', 'h014', 'h015', 'h016', 'h017', 'h018'],
    start_frame=0, end_frame_exclusive=1668, fps=30,
)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def layout_hash():
    """sha256[:16] over every vertical layout/config parameter that can change a pixel."""
    payload = dict(
        format='vertical-layout-v1', W=W, H=H,
        TITLE=TITLE, HOOK=HOOK, CAPTION=CAPTION, BIP=BIP,
        LOOP=LOOP, DOC=DOC, CONV=CONV, CARD=CARD, CAMS=CAMS, RENDER=RENDER,
    )
    return hashlib.sha256(canonical(payload).encode('utf-8')).hexdigest()[:16]


def full_layout_sha256():
    payload = dict(
        format='vertical-layout-v1', W=W, H=H,
        TITLE=TITLE, HOOK=HOOK, CAPTION=CAPTION, BIP=BIP,
        LOOP=LOOP, DOC=DOC, CONV=CONV, CARD=CARD, CAMS=CAMS, RENDER=RENDER,
    )
    return hashlib.sha256(canonical(payload).encode('utf-8')).hexdigest()
