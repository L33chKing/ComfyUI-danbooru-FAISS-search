import re, io, time, json, numpy as np, torch, requests, bs4 as bs
from pathlib import Path
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ------------------------------------------------------------------ #
#  Utilities                                                         #
# ------------------------------------------------------------------ #
def to_tensor(img: Image.Image):
    """
    Convert PIL → (1, H, W, C) torch float32 tensor, values in [0, 1].
    ComfyUI expects this exact layout.
    """
    return torch.from_numpy(np.asarray(img, np.float32) / 255.0).unsqueeze(0)


# ------------------------------------------------------------------ #
#  A single Session reused by every call (keep-alive & connection pool)
# ------------------------------------------------------------------ #
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "comfyui_auto_danbooru"})

# ------------------------------------------------------------------ #
#  Optional CLIP/SigLIP loader (lazy)                                #
# ------------------------------------------------------------------ #
_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ensure_clip(model_name: str = "ViT-L-14"):
    """
    Lazy-load a vision-only CLIP model via open_clip.  Only executed once.
    Returns (model, preprocess_fn).
    """
    global _CLIP_MODEL, _CLIP_PREPROCESS
    if _CLIP_MODEL is not None:
        return _CLIP_MODEL, _CLIP_PREPROCESS

    try:
        import open_clip
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "open_clip is required for real embeddings. "
            "Install with `pip install open_clip_torch`."
        ) from e

    _CLIP_MODEL, _, _CLIP_PREPROCESS = open_clip.create_model_and_transforms(
        model_name, pretrained="openai", device=_DEVICE
    )
    _CLIP_MODEL.eval()
    return _CLIP_MODEL, _CLIP_PREPROCESS


def _embed_image_clip(img_tensor: torch.Tensor) -> np.ndarray:
    """
    Turn a (1, H, W, C) tensor into a CLIP embedding (numpy float32, shape (1, d)).
    """
    model, preprocess = _ensure_clip()
    # tensor → PIL
    h, w = img_tensor.shape[1:3]
    pil_img = Image.fromarray(
        (img_tensor[0].cpu().numpy() * 255).astype(np.uint8).reshape(h, w, 3)
    )
    with torch.no_grad():
        clip_in = preprocess(pil_img).unsqueeze(0).to(_DEVICE)
        emb = model.encode_image(clip_in).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)  # normalize like CLIP indexes
    return emb.cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------ #
#  Combined Danbooru Lookup & Download Node                          #
# ------------------------------------------------------------------ #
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
            },
        }

    @staticmethod
    def _get_index_names():
        # TODO: List available local and remote indexes (stub for now)
        return ["danbooru-clip-vit-l-14", "danbooru-clip-vit-h-14"]

    @staticmethod
    def _get_default_index():
        return "danbooru-clip-vit-l-14"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("IMAGE", "TAGS", "DANBOORU_ID", "SCORES", "IMG_WIDTH", "IMG_HEIGHT")
    FUNCTION = "lookup_and_download"
    CATEGORY = "Danbooru"

    # ------------------------------------------------------------------ #
    #  Main execution                                                    #
    # ------------------------------------------------------------------ #
    def lookup_and_download(
        self,
        mode,
        zoom,
        index_name="danbooru-clip-vit-l-14",
        positive_image=None,
        negative_image=None,
        positive_tags="",
        negative_tags="",
        positive_conditioning=None,
        negative_conditioning=None,
        embedding_model="from_conditioning",
        selected_ratings="General,Sensitive",
        n_neighbours=1,
        api_username="",
        api_key="",
        hf_token="",
    ):
        import faiss
        import os
        import requests

        # ---------- 1. Make sure index files exist ------------------ #
        index_dir = Path("danbooru_indexes")
        index_dir.mkdir(exist_ok=True)
        index_path = index_dir / f"{index_name}.index"
        meta_path = index_dir / f"{index_name}_meta.npy"

        if not index_path.exists() or not meta_path.exists():
            hf_base = f"https://huggingface.co/danbooru-facesearch/{index_name}/resolve/main/"
            for fname in (f"{index_name}.index", f"{index_name}_meta.npy"):
                out_path = index_dir / fname
                if out_path.exists():
                    continue
                print(f"[Danbooru] Downloading {fname} ...")
                r = requests.get(hf_base + fname, timeout=60)
                r.raise_for_status()
                out_path.write_bytes(r.content)

        # ---------- 2. Load index & meta ---------------------------- #
        index = faiss.read_index(str(index_path))
        meta = np.load(str(meta_path), allow_pickle=True).item()  # dict: id -> info
        id_list = np.array(list(meta.keys()))
        dim = index.d  # embedding dimensionality

        # ---------- 3. Build query embedding ------------------------ #
        if positive_image is not None and embedding_model in ("CLIP", "from_conditioning"):
            try:
                query_emb = _embed_image_clip(positive_image)
            except Exception as e:
                print(f"[Danbooru] CLIP embedding failed: {e}")
                query_emb = np.random.randn(1, dim).astype(np.float32)
        else:
            # Fallback: random (until better support for SigLIP / tags / conditionings)
            query_emb = np.random.randn(1, dim).astype(np.float32)

        # ---------- 4. Search FAISS index --------------------------- #
        D, I = index.search(query_emb, n_neighbours)
        top_ids = id_list[I[0]].tolist()
        top_scores = D[0].tolist()

        # ---------- 5. Download results ----------------------------- #
        images, tags_list, id_strs, score_strs, w_list, h_list = [], [], [], [], [], []

        for idx, top_id in enumerate(top_ids):
            url = f"https://danbooru.donmai.us/posts/{top_id}"
            try:
                meta_info = self._get_post_meta(url)
                img_url = meta_info["file_url"]
                tag_str = meta_info["tags"]
                w0, h0 = meta_info["width"], meta_info["height"]

                img_bytes = self._download_with_retry(img_url)
                image_pil = Image.open(io.BytesIO(img_bytes))

                # Resize so that max(w, h) <= zoom
                longest = max(w0, h0)
                if longest > zoom:
                    scale = zoom / float(longest)
                    new_size = (int(w0 * scale), int(h0 * scale))
                    image_pil = image_pil.resize(new_size, Image.LANCZOS)
                else:
                    new_size = (w0, h0)

                image_pil = image_pil.convert("RGB")
                w0, h0 = new_size
            except Exception as e:
                print(f"[Danbooru] Failed fetching post {top_id}: {e}")
                image_pil = Image.new("RGB", (zoom, zoom), (0, 0, 0))
                tag_str = ""
                w0 = h0 = zoom

            images.append(to_tensor(image_pil))
            tags_list.append(tag_str)
            id_strs.append(str(top_id))
            score_strs.append(str(top_scores[idx]))
            w_list.append(w0)
            h_list.append(h0)

        return images, tags_list, id_strs, score_strs, w_list, h_list

    # ------------------------------------------------------------------ #
    #  Helpers: metadata retrieve & image download                       #
    # ------------------------------------------------------------------ #
    def _get_post_meta(self, url: str):
        # Fast JSON API path
        m = re.search(r"/posts/(\d+)", url)
        if m:
            api_url = f"https://danbooru.donmai.us/posts/{m.group(1)}.json"
            try:
                data = _HTTP.get(api_url, timeout=15).json()
                return {
                    "file_url": data["file_url"],
                    "width": data["image_width"],
                    "height": data["image_height"],
                    "tags": data["tag_string_general"],
                }
            except Exception:
                pass  # fall back to HTML scraper

        # HTML fallback (slow but works without API key)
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
    #  Image download with back-off                                   #
    # --------------------------------------------------------------- #
    def _download_with_retry(self, url: str) -> bytes:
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