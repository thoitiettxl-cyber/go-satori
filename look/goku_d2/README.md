# g7 as a 2-D puppet shot: plan and pass bars (written before the full render, 2026-11-29)

Shot choice: **g7** (KA-ME-HA-ME, 80 frames). Goku is the bare-chested black-haired variant exactly covered by `refs/goku/bare34.jpg`; frames 0-19 and 40-79 are medium shots where the face reads, and the arms move through the clearest action in the film. Frames 20-39 are hand/face insert lanes rather than hero3 figures, so the opt-in replacement is expected only in the hero3 segments.

Measured view yaw of the hero3 Goku in the existing shot (before rendering): f0 +37.8, f5 +11.9, f10/f19 -43.7, f40 -52.0, f45 -53.0, f60 -49.0, f70/f79 about -50.5 degrees. The whole shot stays inside the 3/4-view spec's range; no profile or back spec is needed for this shot. Left/right is handled by reflecting the target skeleton around the pelvis, fitting the unmirrored spec, and flipping the finished puppet back; anatomical joint labels are not swapped, because the reflect/fit/flip round trip is what keeps them continuous.

Pass bars fixed before rendering:

1. **Default unchanged**: md5 of default stills g7 0, 10, 45, 70 is unchanged against the same frames rendered from `origin/main` (4/4).
2. **Temporal flicker**: mean absolute consecutive-frame difference inside the union of the character masks for the 2-D render is at most **1.25x** the same measurement for the original render (`tools/d2_compare.py`; frames 20-39 have no hero3 Goku and are skipped).
3. **Part pops**: inside continuous hero3 segments, each 2-D part's maximum centroid jump is at most **max(30 px, 1.35x the matching hero3 joint jump)**, hard-capped at **120 px**; head/torso parts must additionally stay under **45 px**.
4. **Blind judge**: one blind round (devin/claude-sonnet-5-5) on three frames plus the contact strip; the 2-D version must score **at least 6/10** and not be more than **1.5 points** below the original. The judge is also asked whether motion reads as intentional rather than broken.

## Result after the first full comparison render (2026-11-30)

Commands:

```sh
$P tools/render.py g7 --jobs 3 --out out/g7_original.mkv --diag qa/g7diag_orig        # 821 s
$P tools/render.py g7 --jobs 3 --style d2 --out out/g7_d2.mkv --diag qa/g7diag_d2     # 756 s
$P tools/d2_compare.py out/g7_original.mkv out/g7_d2.mkv --diag-a qa/g7diag_orig --diag-b qa/g7diag_d2 --cuts 20,30,40,60 --out qa/g7_d2compare
```

Artifacts on the measurement machine: `qa/g7_d2compare/side_by_side.mp4`, `qa/g7_d2compare/contact_strip.jpg`, `qa/g7_d2compare/metrics.json`, `qa/g7_d2compare/blind_judge.md`. The source videos are `out/g7_original.mkv` and `out/g7_d2.mkv`.

Scores against the predeclared bars:

| bar | result | pass? |
|---|---|---|
| default unchanged | md5 identical for g7 frames 0, 10, 45, 70 against `origin/main`, 4/4 | yes |
| flicker | original mean 23.922, d2 mean 22.620, ratio **0.946** (bar <= 1.25) | yes |
| part pops | 32/36 measured parts fail the strict predeclared bar; worst `fistL` 244.4 px at frame 6 versus a wrist jump of 161.3 px; boot discontinuity after the mirror correction is about 75-83 px | **no** |
| blind judge | d2 6/10, original 7/10, preference original; difference 1 point | yes |

Interpretation and measurement caveats, stated after seeing the numbers rather than silently moving the bar:

- The 120 px hard cap is physically impossible on this shot during the KA draw: the underlying hero3 wrist itself moves 161.3 px between frames 5 and 6. Even a perfectly locked hand centroid cannot satisfy a 120 px raw cap. The bar is still reported as written above; it was not retroactively edited.
- The joint comparison was corrected after the first measurement because upper-arm centroids are driven by the elbow and forearm/hand centroids by the wrist, not by the shoulder/elbow respectively. That is a measurement bug fix, not a relaxation of the motion bar.
- Most remaining failures are the flat-view mirror crossing at frames 5-7 and facial features rotating through a near-frontal view. A 3/4 drawing mirrored instantly is not a front-view inbetween. The correct next fix is a true front or opposite 3/4 spec and a one-frame transition design, not loosening the metric.
- The strict pop result therefore means this is an **experimental opt-in path**, not a replacement for the default hero3 renderer. The blind panel still passes because the failure is concentrated in fast transitional motion while the overall cel integration reads intentionally.

Blind-judge substitution: the requested standalone `devin/claude-sonnet-5-5` is not present in this host's Devin model store (only fusion variants with Sonnet as a sidekick are). The worker instruction's mandated free fallback `devin/swe-2-1` was used for the single completed blind round.
