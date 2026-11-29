# g7 as a 2-D puppet shot: plan and pass bars (written before the full render, 2026-11-29)

Shot choice: **g7** (KA-ME-HA-ME, 80 frames). Goku is the bare-chested black-haired variant exactly covered by `refs/goku/bare34.jpg`; frames 0-19 and 40-79 are medium shots where the face reads, and the arms move through the clearest action in the film. Frames 20-39 are hand/face insert lanes rather than hero3 figures, so the opt-in replacement is expected only in the hero3 segments.

Measured view yaw of the hero3 Goku in the existing shot (before rendering): f0 +37.8, f5 +11.9, f10/f19 -43.7, f40 -52.0, f45 -53.0, f60 -49.0, f70/f79 about -50.5 degrees. The whole shot stays inside the 3/4-view spec's range; no profile or back spec is needed for this shot. Left/right is handled by mirroring, with anatomy swapped in the reflected retarget.

Pass bars fixed before rendering:

1. **Default unchanged**: md5 of default stills g7 0, 10, 45, 70 is unchanged against the same frames rendered from `origin/main` (4/4).
2. **Temporal flicker**: mean absolute consecutive-frame difference inside the union of the character masks for the 2-D render is at most **1.25x** the same measurement for the original render (`tools/d2_compare.py`; frames 20-39 have no hero3 Goku and are skipped).
3. **Part pops**: inside continuous hero3 segments, each 2-D part's maximum centroid jump is at most **max(30 px, 1.35x the matching hero3 joint jump)**, hard-capped at **120 px**; head/torso parts must additionally stay under **45 px**.
4. **Blind judge**: one blind round (devin/claude-sonnet-5-5) on three frames plus the contact strip; the 2-D version must score **at least 6/10** and not be more than **1.5 points** below the original. The judge is also asked whether motion reads as intentional rather than broken.
