import re, io, time, json, numpy as np, torch, requests, bs4 as bs
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, np.float32) / 255.0).unsqueeze(0)


# ------------------------------------------------------------------ #
#  A single Session reused by every call (keep-alive & connection pool)
# ------------------------------------------------------------------ #
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "comfyui_auto_danbooru"})


# ------------------------------------------------------------------ #
#  Combined Danbooru Lookup & Download Node                         #
# ------------------------------------------------------------------ #
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "comfyui-danbooru-lookup" / "modules"))

class DanbooruLookupAndDownload:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["conditioning", "tags_and_images", "hybrid"], {"default": "conditioning"}),
                "zoom": ("INT", {"default": 512, "min": 64, "max": 8192}),
                "index_name": (cls._get_index_names(), {"default": cls._get_default_index()}),
            },
            "optional": {
                "positive_image": ("IMAGE",),
                "negative_image": ("IMAGE",),
                "positive_tags": ("STRING", {"default": "", "multiline": True}),
                "negative_tags": ("STRING", {"default": "", "multiline": True}),
                "positive_conditioning": ("CONDITIONING",),
                "negative_conditioning": ("CONDITIONING",),
                "embedding_model": (["CLIP", "SigLIP", "from_conditioning"], {"default": "from_conditioning"}),
                "selected_ratings": ("STRING", {"default": "General,Sensitive"}),
                "n_neighbours": ("INT", {"default": 1, "min": 1, "max": 10}),
                "api_username": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "hf_token": ("STRING", {"default": ""}),
            }
        }

    @staticmethod
    def _get_index_names():
        # TODO: List available local and remote indexes (stub for now)
        return ["danbooru-clip-vit-l-14", "danbooru-clip-vit-h-14"]

    @staticmethod
    def _get_default_index():
        # TODO: Return the default index name
        return "danbooru-clip-vit-l-14"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("IMAGE", "TAGS", "DANBOORU_ID", "SCORES", "IMG_WIDTH", "IMG_HEIGHT")
    FUNCTION = "lookup_and_download"
    CATEGORY = "Danbooru"

    def lookup_and_download(self, mode, zoom, index_name="danbooru-clip-vit-l-14", positive_image=None, negative_image=None, positive_tags="", negative_tags="", positive_conditioning=None, negative_conditioning=None, embedding_model="from_conditioning", selected_ratings="General,Sensitive", n_neighbours=1, api_username="", api_key="", hf_token=""):
        # --- Load FAISS index and metadata (auto-download if needed) ---
        import faiss
        import os
        import numpy as np
        from pathlib import Path
        import requests

        # Define where indexes are stored
        index_dir = Path("danbooru_indexes")
        index_dir.mkdir(exist_ok=True)
        index_path = index_dir / f"{index_name}.index"
        meta_path = index_dir / f"{index_name}_meta.npy"

        # Download index and metadata if missing
        if not index_path.exists() or not meta_path.exists():
            # Example HuggingFace repo and file structure (customize as needed)
            hf_base = f"https://huggingface.co/danbooru-facesearch/{index_name}/resolve/main/"
            for fname in [f"{index_name}.index", f"{index_name}_meta.npy"]:
                url = hf_base + fname
                out_path = index_dir / fname
                if not out_path.exists():
                    print(f"[Danbooru] Downloading {fname} from HuggingFace...")
                    r = requests.get(url)
                    r.raise_for_status()
                    with open(out_path, "wb") as f:
                        f.write(r.content)

        # Load FAISS index and metadata
        index = faiss.read_index(str(index_path))
        meta = np.load(str(meta_path), allow_pickle=True).item()  # dict: id -> info
        id_list = np.array(list(meta.keys()))
        emb_matrix = np.stack([meta[_id]["embedding"] for _id in id_list])

        # --- Prepare query embedding(s) ---
        # For now, only support positive_image as input (expand as needed)
        if positive_image is not None:
            # Assume positive_image is a torch tensor (1, H, W, C) or (H, W, C)
            # TODO: Use the correct embedding model (CLIP/SigLIP/from_conditioning)
            # For now, use a stub embedding (random vector)
            query_emb = np.random.randn(1, emb_matrix.shape[1]).astype(np.float32)
        else:
            # Fallback: random query
            query_emb = np.random.randn(1, emb_matrix.shape[1]).astype(np.float32)

        # --- Perform FAISS search ---
        D, I = index.search(query_emb, n_neighbours)
        top_ids = id_list[I[0]].tolist()
        top_scores = D[0].tolist()

        # --- Download images and collect results ---
        images = []
        tags_list = []
        id_strs = []
        score_strs = []
        w_list = []
        h_list = []
        for idx, top_id in enumerate(top_ids):
            url = f"https://danbooru.donmai.us/posts/{top_id}"
            try:
                meta_info = self._get_post_meta(url)
                img_url = meta_info["file_url"]
                tag_str = meta_info["tags"]
                w0, h0 = meta_info["width"], meta_info["height"]
                img_bytes = self._download_with_retry(img_url)
                image_ = Image.open(io.BytesIO(img_bytes))
                longest = max(w0, h0)
                if longest > zoom:
                    scale = zoom / float(longest)
                    new_size = (int(w0 * scale), int(h0 * scale))
                    image_ = image_.resize(new_size, Image.LANCZOS)
                else:
                    new_size = (w0, h0)
                image_ = image_.convert("RGB")
                w0, h0 = new_size
            except Exception:
                image_ = Image.new("RGB", (zoom, zoom), (0, 0, 0))
                tag_str = ""
                w0 = h0 = zoom
            images.append(to_tensor(image_))
            tags_list.append(tag_str)
            id_strs.append(str(top_id))
            score_strs.append(str(top_scores[idx]))
            w_list.append(w0)
            h_list.append(h0)

        # Output as lists (ComfyUI supports list outputs)
        return images, tags_list, id_strs, score_strs, w_list, h_list

    # --------------------------------------------------------------- #
    #  1) Fast metadata path: JSON API, fallback to old HTML scrape
    # --------------------------------------------------------------- #
    def _get_post_meta(self, url):
        m = re.search(r"/posts/(\d+)", url)
        if m:                                        # we have a post ID
            api_url = f"https://danbooru.donmai.us/posts/{m.group(1)}.json"
            try:
                data = _HTTP.get(api_url, timeout=15).json()
                return {
                    "file_url":   data["file_url"],
                    "width":      data["image_width"],
                    "height":     data["image_height"],
                    "tags":       data["tag_string_general"],
                }
            except Exception:
                # fall back to scraper below
                pass

        # ---- fallback HTML scrape (your original logic, trimmed) ---
        html = _HTTP.get(url, timeout=30).text
        soup = bs.BeautifulSoup(html, "lxml")

        img_tag = soup.find("img", {"id": "image"})
        file_url = (
            img_tag.get("data-file-url")
            or img_tag.get("src")
            or self._from_li(soup, "post-option-view-large")
        )
        file_url = self._absolute(file_url, url)

        size_li = soup.find("li", {"id": "post-info-size"})
        if size_li:
            w0, h0 = map(int, re.search(r"(\d+)x(\d+)", size_li.text).groups())
        else:
            # unknown size, will be read later
            w0 = h0 = 0

        ul = soup.find("ul", {"class": "general-tag-list"})
        tags = ",".join(
            li["data-tag-name"]
            for li in (ul.find_all("li", recursive=False) if ul else [])
            if li.get("data-tag-name")
        )

        return {"file_url": file_url, "width": w0, "height": h0, "tags": tags}

    @staticmethod
    def _from_li(soup, li_id):
        li = soup.find("li", {"id": li_id})
        return li.a["href"] if li and li.a else None

    @staticmethod
    def _absolute(frag, base):
        frag = re.sub(r"\?.+$", "", frag)
        if frag.startswith("//"):
            return "https:" + frag
        if frag.startswith("/"):
            from urllib.parse import urljoin
            return urljoin(base, frag)
        return frag

    # --------------------------------------------------------------- #
    #  2) Image download with back-off: 3 tries: 0 s, 2 s, 5 s
    # --------------------------------------------------------------- #
    def _download_with_retry(self, url):
        delays = (0, 2, 5)
        for idx, wait in enumerate(delays):
            if wait:
                time.sleep(wait)
            resp = _HTTP.get(url, timeout=60)
            if resp.ok and len(resp.content) > 200:
                return resp.content
            if idx == len(delays) - 1:
                resp.raise_for_status()
        raise RuntimeError("unreachable")
