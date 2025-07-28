"""
ComfyUI custom node: Danbooru Lookup & Download
This package exposes a single node for tag/image/conditioning lookup and image
download.
"""

# The class lives in nodes.py that sits next to this file, *not* in a nested
# package, so we import from ".nodes" instead of ".nodes.nodes".
from .nodes import DanbooruLookupAndDownload

NODE_CLASS_MAPPINGS = {
    "DanbooruLookupAndDownload": DanbooruLookupAndDownload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DanbooruLookupAndDownload": "Danbooru Lookup & Download",
}