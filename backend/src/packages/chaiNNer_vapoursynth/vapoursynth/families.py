"""The generated VapourSynth family nodes (nodes.impl.vapoursynth.schema_gen), from the
function catalog, and the nodes the user made (the layout file's, in Filters after the
built-in ones). Without VapourSynth or a catalog none register; the hand-written nodes
still do."""

from __future__ import annotations

from sanic.log import logger

from nodes.impl.vapoursynth.catalog import current_catalog, storage_dir
from nodes.impl.vapoursynth.filters.layout import LayoutError, node_list, read_layout
from nodes.impl.vapoursynth.schema_gen import (
    ANY_FUNCTION,
    FAMILIES,
    LOAD_CLIP,
    register_families,
)

from ..chains import image_node_output, shown_clip
from . import clips_group, filters_group, functions_group

FUNCTIONS = ("User Functions", ANY_FUNCTION)

_catalog = current_catalog()
_storage = storage_dir()
try:
    _layout = read_layout(_storage) if _storage is not None else {}
except LayoutError as error:
    # Its placements are skipped too (catalog.parse_overlays): no user node has methods.
    logger.warning("No VapourSynth user nodes: %s", error)
    _layout = {}
_user_nodes = [node for node in node_list(_layout) if not node.builtin]
register_families(
    _catalog.methods, clips_group, _catalog.enums, [LOAD_CLIP], on_clip=shown_clip
)
register_families(
    _catalog.methods,
    filters_group,
    _catalog.enums,
    [
        *(f for f in FAMILIES if f != LOAD_CLIP and f not in FUNCTIONS),
        *(node.name for node in _user_nodes),
    ],
    image_node_output,
    keys={node.name: node.key for node in _user_nodes},
)
register_families(
    _catalog.methods, functions_group, _catalog.enums, FUNCTIONS, image_node_output
)
