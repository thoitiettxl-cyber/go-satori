"""vertical — 9:16 vertical-native re-composition layer for pb-format films.

Owns the vertical layout/config/QA contract for Shorts derivatives while the
legacy pb explainer engine (shipped as a hash-locked codepack artifact) stays a
frozen input.  The seam is explicit: this package patches the pb design space
to 1080x1920 (vertical/vspace.py), re-composes each shot kind for 9:16
(vertical/renderers.py), validates the locked editorial selection
(vertical/selection.py), scans caption/BÍP/overlay geometry statically
(vertical/layout_scan.py) and drives remote probe/render/assembly kernels
(vertical/kernels/).  All media compute is remote-only (Colab/Kaggle); nothing
in this package may run media work on the local host.

Pilot: aicirc-s01-coldloop — AI circular chapter 1, shots ai001-ai011,
frames [0, 1176) at 30 fps = 39.2 s.
"""
