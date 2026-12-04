"""Facade re-exporting academic non-fiction diagram chart renderers."""

from __future__ import annotations

from src.diagram_renderer.academic_charts_core import (
    _render_anatomy,
    _render_graph,
    _render_matrix,
    _render_timeline,
    _render_venn,
)
from src.diagram_renderer.academic_charts_logic import (
    _render_decision_tree,
    _render_fishbone,
    _render_pyramid,
    _render_quadrant,
    _render_scale,
)

__all__ = [
    "_render_anatomy",
    "_render_decision_tree",
    "_render_fishbone",
    "_render_graph",
    "_render_matrix",
    "_render_pyramid",
    "_render_quadrant",
    "_render_scale",
    "_render_timeline",
    "_render_venn",
]
