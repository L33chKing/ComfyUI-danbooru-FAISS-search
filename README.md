# ComfyUI Danbooru Lookup & Download

A custom node for ComfyUI that allows Danbooru tag/image/conditioning lookup and direct image download in one node.

## Installation

1. Clone or copy this folder into your `ComfyUI/custom_nodes/` directory:

    ```sh
    # In your ComfyUI/custom_nodes directory:
    git clone <this-repo-url> comfyui_auto_danbooru
    ```

2. (Optional) Install Python dependencies in your ComfyUI environment:

    ```sh
    pip install -r requirements.txt
    ```

## Usage

- Restart ComfyUI. The node will appear as `Danbooru Lookup & Download` in the node list.
- The node combines Danbooru similarity search and image download in one step.

## Requirements

- Python 3.10+
- ComfyUI
- See `requirements.txt` for Python dependencies

## License

MIT