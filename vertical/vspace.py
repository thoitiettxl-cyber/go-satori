"""vertical design-space seam — import BEFORE anything else that touches pb.

The pb engine draws in a fixed 1920x1080 design space: pb/timeline.py holds
W/H, pb/ink.py copies them into module globals at import time, and
Canvas.cam2d clamps its bounded world with hard-coded 1920/1080 constants.
This module is the single isolated seam that turns the engine vertical:

  1. patch pb.timeline.W/H to 1080x1920 before pb.ink is imported;
  2. import pb.ink (it then reads the patched values) and verify;
  3. replace Canvas.cam2d with a W/H-driven bounded-world implementation
     (same semantics as the original, constants derived from W/H).

Everything else in the vertical package imports pb modules only after this
module has run.  The patch is process-local and reversible: nothing in the
legacy codepack tree on disk is modified.
"""

VW, VH = 1080, 1920  # vertical DESIGN space; scale 1.0 -> exact 1080x1920 output


def apply():
    from pb import timeline as T
    T.W, T.H = VW, VH
    from pb import ink
    if ink.W != VW or ink.H != VH:  # ink was imported before the patch — fail loud
        raise RuntimeError(
            f'pb.ink imported before vertical.vspace patch: ink.W/H = {ink.W}/{ink.H}')
    if ink.T.W != VW or ink.T.H != VH:
        raise RuntimeError('pb.timeline patch did not stick')

    def cam2d(self, cx=VW / 2, cy=VH / 2, zoom=1.0, rot_deg=0.0):
        """bounded-world camera for the vertical design space.

        Same contract as pb.ink.Canvas.cam2d (center clamped so the zoomed
        window never samples the void outside the canvas) but derived from the
        patched W/H instead of hard-coded 1920/1080."""
        if zoom > 1e-6:
            hw, hh = (VW / 2) / zoom, (VH / 2) / zoom
            cx = min(max(cx, hw), VW - hw)
            cy = min(max(cy, hh), VH - hh)
        self._cam = (cx, cy, zoom, rot_deg)

    ink.Canvas.cam2d = cam2d
    return ink


apply()
