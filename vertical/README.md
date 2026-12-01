# vertical — 9:16 vertical-native Shorts re-composition layer

Pilot: `aicirc-s01-coldloop` — AI circular chapter 1 (shots `ai001`–`ai011`,
frames `[0, 1176)` at 30 fps = 39.2 s) re-rendered vertical-native at
1080×1920.

## What this is (and is not)

This package owns the **vertical layout/config/QA contract** for Shorts
derivatives of pb-format films.  It is **not** a crop or reframe of the 16:9
master: every shot kind is re-composed for the tall canvas (see
`renderers.py`).  The legacy pb explainer engine travels as a hash-locked
input artifact (`pb-codepack-aicirc.bin`, sha256 pinned in `pack.py`); the
seam is exactly one place — `vspace.py` patches the design space to
1080×1920 in-process, nothing on disk in the legacy tree is modified.  The
reuse is a reversible tradeoff: the legacy engine stays a frozen input, and
every vertical decision (lanes, geometry, cams, QA gates) lives in this
package, so a future full port only has to replace the primitives, not the
contract.

## Module map

| file | role |
|---|---|
| `vspace.py` | design-space seam: patch `pb.timeline` W/H before `pb.ink` import; vertical bounded-world `cam2d` |
| `layout.py` | owned layout contract: lanes, per-kind geometry, hook overlay spec, per-shot cams, render params + hashes |
| `selection.py` | locked editorial selection validation + vertical timeline hash (pure JSON arithmetic) |
| `renderers.py` | `vcircular_loop`, `vdocument_card`, `vconv_db`, `vcard`, hook overlay |
| `render.py` | frame dispatch + shard render driver (no silent horizontal fallback) |
| `probe.py` | representative-frame probe: mid/end/hook frames, contact sheet, blank/edge metrics |
| `layout_scan.py` | static caption/BÍP/hook/node collision scan (pure geometry, runs locally and as a remote hard gate) |
| `assemble.py` | exact audio cut, concat, mux, ffprobe/strict-audio/black-edge/spotcheck QA |
| `kernel_common.py` | shared remote kernel core: input discovery, fail-closed hash gates, tree setup |
| `kernels/` | pushable kernel templates (config inlined by `pack.py`) |
| `pack.py` | deterministic pack builder + kernel-dir generator (local, no media) |

## Compute rule

All media compute is remote-only (Kaggle/Colab).  Locally this package is
used only for: editing, the static layout scan (pure geometry arithmetic),
selection validation, packing, and orchestration.

## Lanes (1080×1920 design px)

```
y   90- 200  TITLE     shot title/banner
y  240- 410  HOOK      first-screen overlay (ai001 frames 0-59 only)
y  430-1490  DIAGRAM   loop nodes/edges, document card, conv cast
y 1520-1640  CAPTION   bottom evidentiary lines, <=2 wrapped lines
y 1670-1900  BÍP       mascot robot strip, bottom-left
```

The hook overlay can never cover captions, attribution, BÍP or the loop
diagram because the lanes are disjoint by construction and
`layout_scan.py` proves it before any frame renders.
