from .nodes import DanbooruLookupAndDownload, GetDanbooru, TagPrompt
from .style_similarity import NODE_CLASS_MAPPINGS as STYLE_NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS as STYLE_NODE_DISPLAY_NAME_MAPPINGS

# Version information
__version__ = "1.8.0"

NODE_CLASS_MAPPINGS = {
    "DanbooruLookupAndDownload": DanbooruLookupAndDownload,
    "GetDanbooru": GetDanbooru,
    "TagPrompt": TagPrompt,
}
NODE_CLASS_MAPPINGS.update(STYLE_NODE_CLASS_MAPPINGS)

NODE_DISPLAY_NAME_MAPPINGS = {
    "DanbooruLookupAndDownload": "Danbooru Image Search",
    "GetDanbooru": "Danbooru Get by URL",
    "TagPrompt": "Danbooru Tag Prompt",
}
NODE_DISPLAY_NAME_MAPPINGS.update(STYLE_NODE_DISPLAY_NAME_MAPPINGS)
