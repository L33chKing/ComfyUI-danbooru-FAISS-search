"""
ComfyUI custom node: Danbooru Lookup & Download
This package exposes a single node for tag/image/conditioning lookup and image download.
"""

from .nodes.nodes import DanbooruLookupAndDownload

NODE_CLASS_MAPPINGS = {
    'DanbooruLookupAndDownload': DanbooruLookupAndDownload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'DanbooruLookupAndDownload': 'Danbooru Lookup & Download',
}