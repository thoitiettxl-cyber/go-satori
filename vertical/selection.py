"""locked editorial selection + vertical timeline hash — static, no media.

The vertical timeline hash covers exactly:
  - the source long-form timeline canonical hash + file sha256 it derives from
  - the locked selection (pilot id, shot ids, frame range, fps)
  - the per-shot timing skeleton of the selected shots (id/start/len/type/
    smash/voice/events) — the fields the soundtrack depends on
  - the black card verbatim text
  - the vertical layout contract sha256 (vertical/layout.py: lanes, geometry,
    hook overlay spec, per-shot cams, render params)

It does NOT cover visual params of the source timeline (titles/captions are
re-used verbatim but laid out by the vertical renderers) nor the legacy
codepack hash (tracked separately in the provenance chain).

validate_selection(timeline_dict) hard-fails on any drift from the locked
editorial selection.  Safe to run locally: JSON arithmetic only.
"""
import hashlib
import json

from vertical import layout

BLACK_CARD = 'AI TRẢ TIỀN MUA THỜI GIAN?'
EXPECTED_LINES = ['housing_c1_%03d' % i for i in range(1, 46)]


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def selected_shots(tl):
    """the ai001-ai011 shot dicts in timeline order."""
    by_id = {s['id']: s for s in tl['shots']}
    return [by_id[i] for i in layout.SELECTION['shot_ids']]


def timing_skeleton(shots):
    return [dict(id=s['id'], start=s['start'], len=s['len'], type=s['type'],
                 smash=bool(s.get('smash')), voice=s.get('voice') or [],
                 events=s.get('events') or [])
            for s in shots]


def validate_selection(tl):
    """hard editorial gates on the source timeline dict; returns problem list."""
    problems = []
    sel = layout.SELECTION
    by_id = {s['id']: s for s in tl['shots']}
    missing = [i for i in sel['shot_ids'] if i not in by_id]
    if missing:
        return [f'missing shot ids: {missing}']
    shots = [by_id[i] for i in sel['shot_ids']]
    # exact contiguous whole-shot coverage [start, end)
    if shots[0]['start'] != sel['start_frame']:
        problems.append(f"first shot starts at {shots[0]['start']} != {sel['start_frame']}")
    for a, b in zip(shots, shots[1:]):
        if a['start'] + a['len'] != b['start']:
            problems.append(f"selection not contiguous at {a['id']}->{b['id']}")
    end = shots[-1]['start'] + shots[-1]['len']
    if end != sel['end_frame_exclusive']:
        problems.append(f"selection end {end} != {sel['end_frame_exclusive']}")
    if tl.get('fps') != sel['fps']:
        problems.append(f"fps {tl.get('fps')} != {sel['fps']}")
    # whole-shot proof: either the selection consumes the standalone timeline
    # exactly, or (long-form extraction case) the next source shot starts at end.
    nxt = [s for s in tl['shots'] if s['start'] == end]
    timeline_end = max(s['start'] + s['len'] for s in tl['shots'])
    if end != timeline_end and not nxt:
        problems.append(f'no source shot starts at {end}: selection is not whole-shot')
    # every selected shot id order matches timeline order
    starts = [s['start'] for s in shots]
    if starts != sorted(starts):
        problems.append('selected shot order is not timeline order')
    # voice lines exactly once, in locked order
    got = []
    for s in shots:
        for v in (s.get('voice') or []):
            got.append(v[0])
    if got != EXPECTED_LINES:
        problems.append(f'voice line coverage/order mismatch: got {got[:6]}... len {len(got)}')
        miss = [x for x in EXPECTED_LINES if x not in got]
        dup = sorted({x for x in got if got.count(x) > 1})
        if miss:
            problems.append(f'missing lines: {miss}')
        if dup:
            problems.append(f'duplicate lines: {dup}')
    # black card verbatim
    cards = [s for s in shots if s['type'] == 'card']
    if len(cards) != 1:
        problems.append(f'{len(cards)} card shots in selection != 1')
    else:
        lines = cards[0].get('params', {}).get('visual', {}).get('lines', [])
        if lines != [BLACK_CARD]:
            problems.append(f'black card text {lines!r} != locked {BLACK_CARD!r}')
    # no mid-shot voice overrun: every voice line must end inside its shot
    for s in shots:
        for v in (s.get('voice') or []):
            off, dur = v[1], (v[2] if len(v) > 2 else 40)
            if off + dur > s['len']:
                problems.append(f"{s['id']} voice {v[0]} overruns shot end")
    return problems


def vertical_timeline_hash(tl, source_timeline_file_sha256=None):
    """sha256 over the exact vertical-timeline payload (see module docstring)."""
    shots = selected_shots(tl)
    payload = dict(
        format='vertical-timeline-v1',
        pilot_id=layout.SELECTION['pilot_id'],
        source_timeline_hash=tl.get('timeline_hash'),
        source_timeline_file_sha256=source_timeline_file_sha256,
        selection=dict(layout.SELECTION),
        black_card=BLACK_CARD,
        shot_skeleton=timing_skeleton(shots),
        layout_sha256=layout.full_layout_sha256(),
    )
    return hashlib.sha256(_canon(payload).encode('utf-8')).hexdigest()


def vertical_timeline_payload(tl, source_timeline_file_sha256=None):
    shots = selected_shots(tl)
    return dict(
        format='vertical-timeline-v1',
        pilot_id=layout.SELECTION['pilot_id'],
        source_timeline_hash=tl.get('timeline_hash'),
        source_timeline_file_sha256=source_timeline_file_sha256,
        selection=dict(layout.SELECTION),
        black_card=BLACK_CARD,
        shot_skeleton=timing_skeleton(shots),
        layout_sha256=layout.full_layout_sha256(),
    )
