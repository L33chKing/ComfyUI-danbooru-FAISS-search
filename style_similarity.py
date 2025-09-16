import io
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import numpy as np
import torch
from PIL import Image

# Reuse utilities
from .nodes import ensure_dependency, download_file, to_tensor

try:
    import faiss  # type: ignore
except Exception:
    faiss = ensure_dependency("FAISS", "faiss-cpu", "faiss")

"""Learned style similarity node (external model integration).
Requirements implemented per user:
 1. Downloads happen only when the node executes (search method) – no large file fetch at import time.
 2. Supports selecting checkpoint version v0.2 or v0.3 via node UI; each downloaded on demand & cached.
 3. Removed torchvision dependency – all resizing / center-crop / normalization done with pure PIL + numpy.

Resources (large):
  embs.npz (~460MB)  | urls.txt (~22MB)  | style-extractor-v0.2.0.ckpt (~374MB) | style-extractor-v0.3.0.ckpt (~88MB)

Security note: Loading the checkpoint uses torch.load (pickle). Source must be trusted.
"""

_RESOURCE_BASE = "https://huggingface.co/spaces/gustproof/style-similarity/resolve/main"
_EMB_FILE = "embs.npz"
_URLS_FILE = "urls.txt"
_CKPTS = {
    "v0.2": "style-extractor-v0.2.0.ckpt",
    "v0.3": "style-extractor-v0.3.0.ckpt",
}

_NODE_DIR = Path(__file__).parent
_STYLE_DIR = _NODE_DIR / "style_resources"
_STYLE_DIR.mkdir(exist_ok=True)

# Caches keyed by version
_MODELS: dict[tuple[str,str], torch.nn.Module] = {}  # key: (version, device)
_INDEX = None  # single index for embeddings (shared across versions)
_URLS: List[str] | None = None
_EMB_DIM = None  # dimension of stored embeddings
_DIM_WARNED: set[str] = set()  # track versions warned about dim coercion
_INDEX_PATH = _STYLE_DIR / "style_hnsw_raw.index"  # new raw-distance index (no normalization)

_LOCK = threading.RLock()  # guard index/model build race conditions
_OVERLAY_WARNED = False  # one-time warn if overlay drawing fails

_DEF_AREA = (518 * 1.3) ** 2  # same constant used externally
_DEF_D = 14  # patch size divisor
_TARGET_TEXT_WIDTH_FRAC = 0.40  # fraction of image width
_MIN_TEXT_HEIGHT_FRAC = 0.12    # minimum fraction of image height

from torchvision.transforms import Compose, Resize, ToTensor, Normalize, CenterCrop, InterpolationMode  # type: ignore

_HAS_TV = True  # hard requirement per user (no fallbacks)


def _patch_attention_modules(model: torch.nn.Module):
    """Inject Identity norm into timm Attention modules missing .norm.
    Some checkpoints were saved with a timm version whose Attention.forward expected .norm; newer builds
    may construct Attention without that attribute causing AttributeError. We defensively add Identity.
    """
    patched = 0
    for m in model.modules():
        # Class name check avoids importing timm internals directly
        if m.__class__.__name__ == "Attention" and not hasattr(m, "norm"):
            setattr(m, "norm", torch.nn.Identity())
            patched += 1
    if patched:
        print(f"[StyleLearned] Patched {patched} Attention module(s) with Identity norm")


def _patch_vit_forward(model: torch.nn.Module):
    """Patch VisionTransformer to avoid attributes missing in different timm versions (pool_include_prefix, etc.).
    We call forward_features then perform simple pooling manually.
    """
    if model.__class__.__name__ != "VisionTransformer":
        return
    if getattr(model, "__patched_custom_forward", False):
        return

    orig_forward_features = getattr(model, "forward_features", None)
    if not callable(orig_forward_features):
        return

    def custom_forward(x, *args, **kwargs):
        feats = orig_forward_features(x, *args, **kwargs)
        # feats may be (B, N, C) or already pooled. Handle common timm shapes.
        if isinstance(feats, torch.Tensor):
            if feats.ndim == 3:  # (B, N, C)
                # Prefer CLS token if first token; fallback to mean.
                cls = feats[:, 0]
                if torch.isfinite(cls).all():
                    out = cls
                else:
                    out = feats.mean(dim=1)
            elif feats.ndim == 2:
                out = feats
            else:
                out = feats.view(feats.shape[0], -1)
        elif isinstance(feats, (list, tuple)) and feats:
            t0 = feats[0]
            if isinstance(t0, torch.Tensor):
                if t0.ndim == 3:
                    out = t0[:,0]
                elif t0.ndim == 2:
                    out = t0
                else:
                    out = t0.view(t0.shape[0], -1)
            else:
                raise RuntimeError("Unsupported feature output type")
        else:
            raise RuntimeError("forward_features returned unsupported structure")
        return out

    model.forward = custom_forward  # type: ignore
    setattr(model, "__patched_custom_forward", True)
    print("[StyleLearned] Patched VisionTransformer forward to custom pooling")

if faiss is None:
    try:
        faiss = ensure_dependency("FAISS", "faiss-cpu", "faiss")
    except Exception:
        faiss = None

def _assert_tv():
    if not _HAS_TV:
        raise RuntimeError("torchvision is required (no fallbacks allowed)")

def _build_transform():
    _assert_tv()
    def MyResize(area, d):
        def f(im: Image.Image):
            w, h = im.size
            s = (area / (w * h)) ** 0.5
            wd = int(s * w / d)
            hd = int(s * h / d)
            wd = max(1, wd); hd = max(1, hd)
            cand = []
            for i in (0,1):
                for j in (0,1):
                    ww = wd + i
                    hh = hd + j
                    W = ww * d
                    H = hh * d
                    if W * H <= area:
                        cand.append((ww, hh, W, H))
            if not cand:
                cand.append((wd, hd, wd*d, hd*d))
            def ar_err(W,H):
                return 1 - min(W/H, w/h) / max(W/H, w/h)
            ww, hh, Wt, Ht = min(cand, key=lambda c: ar_err(c[2], c[3]))
            resize_size = (int(h * Wt / w), Wt) if (Wt / w) > (Ht / h) else (Ht, int(w * Ht / h))
            return Compose([
                Resize(resize_size, InterpolationMode.BICUBIC),
                CenterCrop((Ht, Wt)),
            ])(im)
        return f
    return Compose([
        MyResize(_DEF_AREA, _DEF_D),
        ToTensor(),
        Normalize(mean=[0.4850, 0.4560, 0.4060], std=[0.2290, 0.2240, 0.2250]),
    ])

_TV_TRANSFORM = _build_transform()

def _coerce_input_to_pils(query_image) -> List[Image.Image]:
    """Normalize supported ComfyUI IMAGE / list / tensor inputs into a list of RGB PIL images.
    Accepts:
      - Single tensor (H,W,C) or (1,H,W,C) or (B,H,W,C)
      - List of IMAGE items (PIL or tensor)
      - Single PIL.Image
    """
    pil_images: List[Image.Image] = []
    import numpy as _np
    import torch as _torch
    from PIL import Image as _PIL
    ttype = type(query_image)
    if isinstance(query_image, _torch.Tensor):
        t = query_image
        if t.dim() == 4:  # batch
            for i in range(t.shape[0]):
                ti = t[i]
                arr = ti.cpu().numpy()
                if arr.shape[-1] != 3:
                    arr = _np.transpose(arr, (1,2,0))
                arr = (arr*255).clip(0,255).astype(_np.uint8)
                pil_images.append(_PIL.fromarray(arr).convert("RGB"))
        else:
            arr = t.cpu().numpy()
            if arr.shape[-1] != 3:
                arr = _np.transpose(arr, (1,2,0))
            arr = (arr*255).clip(0,255).astype(_np.uint8)
            pil_images.append(_PIL.fromarray(arr).convert("RGB"))
    elif isinstance(query_image, list):
        for item in query_image:
            if isinstance(item, Image.Image):
                pil_images.append(item.convert("RGB"))
            elif isinstance(item, _torch.Tensor):
                ti = item
                if ti.dim() == 4:
                    ti = ti[0]
                arr = ti.cpu().numpy()
                if arr.shape[-1] != 3:
                    arr = _np.transpose(arr, (1,2,0))
                arr = (arr*255).clip(0,255).astype(_np.uint8)
                pil_images.append(Image.fromarray(arr).convert("RGB"))
            else:
                raise TypeError(f"Unsupported item in query list: {type(item)}")
    elif isinstance(query_image, Image.Image):
        pil_images.append(query_image.convert("RGB"))
    else:
        raise TypeError(f"Unsupported query_image type: {ttype}")
    if not pil_images:
        raise ValueError("No valid query images provided")
    return pil_images


def _emb_path() -> Path:
    return _STYLE_DIR / _EMB_FILE

def _urls_path() -> Path:
    return _STYLE_DIR / _URLS_FILE

def _ckpt_path(version: str) -> Path:
    return _STYLE_DIR / _CKPTS[version]


def _ensure_download_embeddings():
    p_emb = _emb_path()
    if not p_emb.exists():
        url = f"{_RESOURCE_BASE}/{_EMB_FILE}"
        print(f"[StyleLearned] Downloading embeddings -> {p_emb.name}")
        if not download_file(url, p_emb, desc="style embeddings"):
            raise RuntimeError("Failed to download embeddings file")
    p_urls = _urls_path()
    if not p_urls.exists():
        url = f"{_RESOURCE_BASE}/{_URLS_FILE}"
        print(f"[StyleLearned] Downloading urls -> {p_urls.name}")
        if not download_file(url, p_urls, desc="style urls"):
            raise RuntimeError("Failed to download urls file")
    return p_emb, p_urls


def _ensure_model(version: str, device: str) -> torch.nn.Module:
    if version not in _CKPTS:
        raise ValueError(f"Unsupported model version: {version}")
    key = (version, device)
    if key in _MODELS:
        return _MODELS[key]
    # Download checkpoint if missing
    ckpt = _ckpt_path(version)
    if not ckpt.exists():
        url = f"{_RESOURCE_BASE}/{_CKPTS[version]}"
        print(f"[StyleLearned] Downloading checkpoint {version} -> {ckpt.name}")
        if not download_file(url, ckpt, desc=f"style ckpt {version}"):
            raise RuntimeError(f"Failed to download checkpoint {version}")
    # Direct ckpt load (trusted source). Supports checkpoint dict with 'model' or raw module / state dict.
    ckpt_obj = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(ckpt_obj, dict):
        if 'model' in ckpt_obj and isinstance(ckpt_obj['model'], torch.nn.Module):
            m = ckpt_obj['model']
        elif 'state_dict' in ckpt_obj and isinstance(ckpt_obj['state_dict'], dict):
            # Need architecture; attempt common key storing class path fallback unsupported.
            raise RuntimeError("Checkpoint contains only state_dict without architecture; unsupported format.")
        else:
            # Maybe pure state dict (flat); treat as error to avoid silent mismatch
            raise RuntimeError("Unsupported checkpoint dict structure (expected 'model').")
    elif isinstance(ckpt_obj, torch.nn.Module):
        m = ckpt_obj
    else:
        raise RuntimeError("Unrecognized checkpoint content type.")
    print(f"[StyleLearned] Loaded checkpoint: {ckpt.name}")
    _patch_attention_modules(m)
    _patch_vit_forward(m)
    m.eval()
    # Removed dynamic embedding dim inference (index dimension comes from stored FAISS index build).
    # Move model
    target_device = device
    if device == "cuda":
        if torch.cuda.is_available():
            m = m.to("cuda")
            # Enable cudnn benchmark for potential speedup (images have fixed-ish sizes post-transform)
            try:
                torch.backends.cudnn.benchmark = True  # type: ignore[attr-defined]
            except Exception:
                pass
            # One-time warmup to compile kernels & allocate caches
            if not getattr(m, "__style_warmup_done", False):
                try:
                    with torch.no_grad():
                        dummy = torch.randn(1, 3, 518, 518, device="cuda")
                        _ = m(dummy)
                    setattr(m, "__style_warmup_done", True)
                except Exception as e:
                    print(f"[StyleLearned] Warmup failed (non-fatal): {e}")
        else:
            print("[StyleLearned] Requested CUDA but not available, using CPU")
            target_device = "cpu"
    _MODELS[(version, target_device)] = m
    return _MODELS[(version, target_device)]


def _ensure_index():
    """Load (or build + persist) the FAISS index & URL list.
    First run cost dominated by: downloading large .npz/.txt, loading into RAM, building HNSW graph.
    We persist the built index to disk so subsequent sessions skip reconstruction.
    """
    global _INDEX, _URLS, _EMB_DIM
    if _INDEX is not None and _URLS is not None:
        return _INDEX, _URLS
    with _LOCK:
        if _INDEX is not None and _URLS is not None:  # double-checked
            return _INDEX, _URLS
        p_emb, p_urls = _ensure_download_embeddings()
        # Fast path: if cached index exists, load it (still need URLs)
        if _INDEX_PATH.exists():
            try:
                if faiss is None:
                    raise RuntimeError("faiss not available; install faiss-cpu")
                idx = faiss.read_index(str(_INDEX_PATH))
                _EMB_DIM = idx.d
                with open(p_urls, "r", encoding="utf-8", errors="ignore") as f:
                    urls = [ln.strip() for ln in f if ln.strip()]
                _INDEX, _URLS = idx, urls
                return _INDEX, _URLS
            except Exception as e:
                print(f"[StyleLearned] WARNING: failed to load cached index ({e}); rebuilding")
        # Build path
        # Use mmap to reduce peak memory if possible
        arrs = np.load(str(p_emb), mmap_mode='r')
        ys = None
        for v in arrs.values():
            ys = np.asarray(v)
            break
        if ys is None:
            raise RuntimeError("embs.npz contained no arrays")
        if ys.dtype != np.float32:
            ys = ys.astype(np.float32)
    # NOTE: Do NOT normalize embedding rows; external app uses raw model output for distance values
        _EMB_DIM = ys.shape[1]
        if faiss is None:
            raise RuntimeError("faiss not available; install faiss-cpu")
        idx = faiss.IndexHNSWFlat(int(_EMB_DIM), 32)
        add_fn = getattr(idx, "add", None)
        if add_fn:
            add_fn(np.ascontiguousarray(ys))
        # Persist index for faster subsequent start
        try:
            faiss.write_index(idx, str(_INDEX_PATH))
        except Exception as e:
            print(f"[StyleLearned] WARNING: could not persist index ({e})")
        with open(p_urls, "r", encoding="utf-8", errors="ignore") as f:
            urls = [ln.strip() for ln in f if ln.strip()]
        if len(urls) != ys.shape[0]:
            print(f"[StyleLearned] WARNING: urls count {len(urls)} != embeddings {ys.shape[0]}")
            urls = urls[: ys.shape[0]]
        _INDEX, _URLS = idx, urls
        return _INDEX, _URLS


def _embed_image(pil: Image.Image, model: torch.nn.Module, debug=False) -> np.ndarray:
    with torch.no_grad():
        proc = _TV_TRANSFORM(pil)
        if not isinstance(proc, torch.Tensor):
            raise RuntimeError("Transform did not return tensor (unexpected)")
        if debug:
            print(f"[StyleLearned][Debug] tensor shape: {tuple(proc.shape)}")
        # Ensure tensor device matches model
        device = next(model.parameters()).device
        batch = proc.unsqueeze(0)
        if device.type == 'cuda':  # type: ignore[attr-defined]
            try:
                batch = batch.pin_memory()
            except Exception:
                pass
        out = model(batch.to(device, non_blocking=True))
        if isinstance(out, dict):
            for k in ("embedding", "emb", "style", "style_emb"):
                if k in out and isinstance(out[k], torch.Tensor):
                    out = out[k]
                    break
            if isinstance(out, dict):  # fallback: first tensor value
                for v in out.values():
                    if isinstance(v, torch.Tensor):
                        out = v; break
        if not isinstance(out, torch.Tensor):
            raise RuntimeError(f"Model forward output unsupported type: {type(out)}")
        if out.ndim == 2:
            v = out[0]
        else:
            v = out.reshape(-1)
    v = v.detach().cpu().float().numpy().astype(np.float32)
    # Query also left unnormalized to reproduce raw FAISS distances like external app
    return v


def _coerce_dim(emb: np.ndarray, version: str) -> np.ndarray:
    if _EMB_DIM is None:
        return emb
    d = emb.shape[0]
    if d == _EMB_DIM:
        return emb
    # Coerce: if larger, truncate; if smaller, pad zeros
    if version not in _DIM_WARNED:
        print(f"[StyleLearned] WARNING: embedding dim {d} != index dim {_EMB_DIM} (version {version}); coercing")
        _DIM_WARNED.add(version)
    if d > _EMB_DIM:
        emb = emb[:_EMB_DIM]
    else:
        pad = np.zeros((_EMB_DIM - d,), dtype=emb.dtype)
        emb = np.concatenate([emb, pad])
    # Re-normalize after coercion
    emb /= (np.linalg.norm(emb) + 1e-12)
    return emb


class StyleSimilarity:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_image": ("IMAGE",),
                "max_images": ("INT", {"default": 4, "min": 1, "max": 100, "label": "Max Images"}),
            },
            "optional": {
                "model_version": (["v0.2", "v0.3"], {"default": "v0.3", "tooltip": "Select which checkpoint to use (downloads on first use)."}),
                "download_size": (["preview", "thumbnail", "large", "full"], {"default": "preview", "tooltip": "Image size (smallest→largest): preview=preview_file_url, thumbnail=original list URL, large=large_file_url, full=file_url."}),
                "overlay_similarity": ("BOOLEAN", {"default": False, "tooltip": "If enabled, paint similarity score on each image."}),
                # Default disable_api True as requested
                "disable_api": ("BOOLEAN", {"default": True, "label": "Disable API", "tooltip": "If true, skip metadata lookup (MD5->post) and do not upgrade image sizes or fetch IDs."}),
            }
        }
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    # Renamed primary output to match other nodes
    RETURN_NAMES = ("IMAGE", "URLS", "IDS")
    OUTPUT_IS_LIST = (True, True, True)
    FUNCTION = "search"
    CATEGORY = "Danbooru/Style"

    def search(self, input_image, max_images=4, model_version="v0.3", download_size="preview", overlay_similarity=False, disable_api=True):
        try:
            # Accept single image tensor, batch tensor (B,H,W,C) or list of IMAGE items
            pil_images = _coerce_input_to_pils(input_image)
            # Ensure index (embeddings + urls) present
            index, urls = _ensure_index()
            # Ensure model for selected version
            # GPU-first fallback to CPU
            dev_choice = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                model = _ensure_model(model_version, dev_choice)
            except Exception:
                if dev_choice == "cuda":
                    # Retry on CPU
                    model = _ensure_model(model_version, "cpu")
                else:
                    raise
            # Embed queries
            emb_list = [_coerce_dim(_embed_image(p, model, debug=False).astype(np.float32), model_version) for p in pil_images]
            if _EMB_DIM is not None and emb_list[0].shape[0] != _EMB_DIM:
                print(f"[StyleLearned] WARNING: Query embedding dim {emb_list[0].shape[0]} != index dim {_EMB_DIM}")
            if faiss is None:
                raise RuntimeError("faiss not available; install faiss-cpu")
            search_fn = getattr(index, "search", None)
            if not search_fn:
                raise RuntimeError("FAISS index missing search method")
            max_images_int = max(1, min(int(max_images), len(urls)))
            # High accuracy mode always: large efSearch + expansion multiplier
            if hasattr(index, 'hnsw'):
                try:
                    index.hnsw.efSearch = max(128, max_images_int * 8)
                except Exception:
                    pass
            expansion_mult = 6
            if len(emb_list) == 1:
                expansion = min(len(urls), max_images_int * expansion_mult)
                q2 = emb_list[0].reshape(1, -1)
                q2 = np.ascontiguousarray(q2.astype(np.float32))
                D, I = search_fn(q2, expansion)
                best = {idx: dist for dist, idx in zip(D[0].tolist(), I[0].tolist())}
            else:
                expansion = min(len(urls), max_images_int * expansion_mult)
                batch = np.vstack([e.reshape(1, -1) for e in emb_list]).astype(np.float32)
                batch = np.ascontiguousarray(batch)
                D, I = search_fn(batch, expansion)
                best: dict[int, float] = {}
                Q = D.shape[0]
                for qi in range(Q):
                    rowD = D[qi]
                    rowI = I[qi]
                    for dist, idx in zip(rowD.tolist(), rowI.tolist()):
                        if idx not in best or dist < best[idx]:
                            best[idx] = dist
            # Always perform exact re-ranking for stability
            if best:
                reconstruct = getattr(index, 'reconstruct', None)
                if reconstruct is not None:
                    for idx_id in list(best.keys()):
                        try:
                            vec = reconstruct(idx_id)
                            qv = emb_list[0]
                            diff = qv - vec
                            dist_exact = float(np.dot(diff, diff))
                            if dist_exact < best[idx_id]:
                                best[idx_id] = dist_exact
                        except Exception:
                            continue
            sorted_pairs = sorted(best.items(), key=lambda kv: kv[1])[:max_images_int]
            ids = [i for i, _ in sorted_pairs]
            dists = [d for _, d in sorted_pairs]
            out_urls = [urls[i] for i in ids]
            # Prepare parallel metadata + image download. We'll optionally upgrade URL based on selected size via MD5 lookup.
            # Parallel download each image (best-effort) to reduce wall time.
            images: List[torch.Tensor | None] = [None] * len(out_urls)
            import requests, time

            def _extract_md5(u: str):
                import re
                # CDN variants place md5 as last path component (possibly in subfolders) before extension
                m = re.search(r"/([0-9a-f]{32})\.[a-zA-Z0-9]{3,4}$", u)
                if m:
                    return m.group(1)
                return None

            def _fetch_meta_by_md5(md5: str):
                import requests
                try:
                    api_url = f"https://danbooru.donmai.us/posts.json?md5={md5}"
                    r = requests.get(api_url, timeout=15)
                    if r.ok:
                        js = r.json()
                        if isinstance(js, list) and js:
                            return js[0]
                        if isinstance(js, dict):
                            return js
                except Exception:
                    return None
                return None

            def _choose_size(meta: dict, default_url: str):
                # download_size mapping: full->file_url, large->large_file_url, preview->preview_file_url, thumbnail->original list URL
                if not isinstance(meta, dict):
                    return default_url, ""
                post_id = str(meta.get("id", ""))
                if download_size == "thumbnail":
                    return default_url, post_id
                if download_size == "full":
                    return meta.get("file_url") or meta.get("large_file_url") or meta.get("preview_file_url") or default_url, post_id
                if download_size == "large":
                    return meta.get("large_file_url") or meta.get("file_url") or meta.get("preview_file_url") or default_url, post_id
                # preview
                return meta.get("preview_file_url") or meta.get("large_file_url") or meta.get("file_url") or default_url, post_id

            def _maybe_upgrade_with_api(u: str):
                if disable_api:
                    return u, ""  # preserve original URL, blank ID
                md5 = _extract_md5(u)
                if not md5:
                    return u, ""
                meta = _fetch_meta_by_md5(md5)
                if not meta:
                    return u, ""  # fallback to original
                chosen_url, pid = _choose_size(meta, u)
                return chosen_url, pid

            def fetch(idx_url):
                idx, u = idx_url
                tensor_img = None
                chosen_id = ""
                # Fast-path: API disabled + thumbnail means we keep original URL and skip md5 work
                if disable_api and download_size == "thumbnail":
                    final_url, chosen_id = u, ""
                else:
                    final_url, chosen_id = _maybe_upgrade_with_api(u)
                for attempt in range(3):
                    try:
                        resp = requests.get(final_url, timeout=30)
                        if not resp.ok or len(resp.content) < 200:
                            raise ValueError("bad response")
                        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                        tensor_img = to_tensor(img)
                        break
                    except Exception:
                        if attempt < 2:
                            time.sleep(1.2 * (attempt + 1))
                if tensor_img is None:
                    ph = Image.new("RGB", (512, 512), (0, 0, 0))
                    tensor_img = to_tensor(ph)
                return idx, tensor_img, final_url, chosen_id

            max_workers = min(8, len(out_urls)) or 1
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = [ex.submit(fetch, (i, u)) for i, u in enumerate(out_urls)]
                upgraded_urls: list[str] = ["" for _ in out_urls]
                ids_found: list[str] = ["" for _ in out_urls]
                for fut in as_completed(futures):
                    i, tensor_img, f_url, pid = fut.result()
                    images[i] = tensor_img
                    upgraded_urls[i] = f_url
                    ids_found[i] = pid or ""
            images = [im for im in images if im is not None]
            # Optional similarity overlay on images
            if overlay_similarity and len(dists) == len(images):
                from PIL import ImageDraw, ImageFont
                global _OVERLAY_WARNED
                font = None
                try:
                    font = ImageFont.load_default()
                except Exception:
                    font = None
                for i, (im_tensor, dist) in enumerate(zip(images, dists)):
                    try:
                        if im_tensor is None:
                            continue
                        t = im_tensor
                        # Accept shapes: (1,H,W,C) ComfyUI standard; (C,H,W) possible internal forms
                        if isinstance(t, torch.Tensor):
                            if t.dim() == 4 and t.shape[0] == 1:
                                t = t[0]
                            # Now expect (H,W,C) or (C,H,W)
                            if t.shape[0] in (1,3) and t.shape[-1] != 3:
                                # Probably (C,H,W) -> convert
                                t = t.permute(1,2,0)
                            arr = t.detach().cpu().numpy()
                        else:
                            continue
                        if arr.max() <= 1.01:
                            arr = (arr*255).clip(0,255).astype('uint8')
                        else:
                            arr = arr.clip(0,255).astype('uint8')
                        # Raw squared L2 distance already provided as 'dist'
                        pil = Image.fromarray(arr)
                        draw = ImageDraw.Draw(pil)
                        # Target: width ~20% of image width; ensure height >=6% of image height
                        H, W = pil.height, pil.width
                        txt = f"Distance: {dist:.1f}"  # one‑decimal raw distance
                        target_txt_w = _TARGET_TEXT_WIDTH_FRAC * W
                        min_txt_h = _MIN_TEXT_HEIGHT_FRAC * H
                        # Attempt to use a scalable TTF for accurate sizing; fallback to default bitmap font.
                        use_font = font
                        ttf_path = _STYLE_DIR / 'DejaVuSans.ttf'
                        dyn_font = None
                        if ttf_path.exists():
                            try:
                                # Binary search for largest font size whose rendered width <= target (with small tolerance)
                                lo, hi = 4, max(5, int(W))  # upper bound generous
                                best_font = None
                                best_w = None
                                # Limit iterations to avoid long loops on large images
                                iter_count = 0
                                while lo <= hi and iter_count < 14:
                                    iter_count += 1
                                    mid = (lo + hi) // 2
                                    try:
                                        test_font = ImageFont.truetype(str(ttf_path), size=mid)
                                    except Exception:
                                        # If truetype fails once, break to fallback
                                        best_font = None
                                        break
                                    # Measure width
                                    try:
                                        if hasattr(ImageDraw.ImageDraw, 'textbbox'):
                                            bbox = draw.textbbox((0,0), txt, font=test_font)
                                            w_mid = bbox[2] - bbox[0]
                                        else:
                                            w_mid = draw.textlength(txt, font=test_font) if hasattr(draw, 'textlength') else len(txt) * mid * 0.6
                                    except Exception:
                                        w_mid = len(txt) * mid * 0.6
                                    if w_mid <= target_txt_w:
                                        best_font = test_font
                                        best_w = w_mid
                                        lo = mid + 1
                                    else:
                                        hi = mid - 1
                                if best_font is not None:
                                    dyn_font = best_font
                                    use_font = dyn_font
                                else:
                                    try:
                                        dyn_font = ImageFont.truetype(str(ttf_path), size=int(0.1 * W))
                                        use_font = dyn_font
                                    except Exception:
                                        pass
                            except Exception:
                                pass
                        # Measure final text size
                        try:
                            if hasattr(draw, 'textbbox'):
                                bbox = draw.textbbox((0,0), txt, font=use_font)
                                tw = bbox[2] - bbox[0]
                                th = bbox[3] - bbox[1]
                            elif hasattr(draw, 'textlength'):
                                tw = int(draw.textlength(txt, font=use_font))
                                base_sz = int(getattr(use_font, 'size', 12)) if use_font else 12
                                th = base_sz
                            else:
                                tw, th = (len(txt) * 6, 12)
                        except Exception:
                            tw, th = (len(txt) * 6, 12)
                        pad_x = 4; pad_y = 2
                        # If scalable font height is below required min, attempt upscale (respect width tolerance)
                        if use_font is not font and th < 0.98 * min_txt_h and hasattr(use_font, 'size'):
                            try:
                                scale_needed = min_txt_h / max(1, th)
                                new_size = int(getattr(use_font, 'size', 12) * scale_needed)
                                if new_size > getattr(use_font, 'size', 12):
                                    bigger_font = ImageFont.truetype(str(ttf_path), size=new_size)
                                    if hasattr(draw, 'textbbox'):
                                        bb2 = draw.textbbox((0,0), txt, font=bigger_font)
                                        tw2 = bb2[2]-bb2[0]; th2 = bb2[3]-bb2[1]
                                    else:
                                        tw2 = int(draw.textlength(txt, font=bigger_font)) if hasattr(draw,'textlength') else len(txt)*new_size*0.6
                                        th2 = new_size
                                    if tw2 <= target_txt_w * 1.3:  # avoid overshoot
                                        use_font = bigger_font
                                        tw, th = tw2, th2
                            except Exception:
                                pass
                        # Decide whether we need raster scaling (bitmap font or still outside tolerances)
                        need_raster = False
                        if use_font is font:
                            need_raster = (tw < 0.85*target_txt_w or tw > 1.15*target_txt_w or th < 0.85*min_txt_h)
                        else:
                            if th < 0.85*min_txt_h:
                                need_raster = True
                        if need_raster:
                            try:
                                # Render on its own RGBA canvas then resize to meet width/height targets, with extra bottom padding.
                                bottom_extra = max(4, int(th * 0.6))
                                tmp = Image.new("RGBA", (int(tw + pad_x*2), int(th + pad_y + bottom_extra)), (0,0,0,255))
                                td = ImageDraw.Draw(tmp)
                                td.text((pad_x, pad_y), txt, fill=(255,255,255,255), font=use_font)
                                scale_w = target_txt_w / max(1, tmp.width)
                                scale_h = min_txt_h / max(1, tmp.height)
                                scale = max(scale_w, scale_h, 1.0)
                                desired_w = max(1, int(tmp.width * scale))
                                desired_h = max(1, int(tmp.height * scale))
                                if desired_w > target_txt_w * 1.4:
                                    desired_w = int(target_txt_w)
                                    aspect = tmp.height / max(1, tmp.width)
                                    desired_h = max(1, int(desired_w * aspect))
                                try:
                                    from PIL import Image as _PILImage
                                    if hasattr(_PILImage, 'Resampling') and hasattr(_PILImage.Resampling, 'LANCZOS'):
                                        resample_method = _PILImage.Resampling.LANCZOS
                                    else:
                                        resample_method = getattr(_PILImage, 'LANCZOS', getattr(_PILImage, 'BICUBIC', getattr(_PILImage, 'NEAREST', 0)))
                                except Exception:
                                    resample_method = 0
                                tmp = tmp.resize((desired_w, desired_h), resample_method)
                                pil.paste(tmp.convert("RGB"), (0,0))
                                images[i] = to_tensor(pil)
                                continue
                            except Exception:
                                pass
                        bottom_extra = max(4, int(th * 0.6))
                        box_w = tw + pad_x*2
                        box_h = th + pad_y + bottom_extra
                        draw.rectangle([0,0, box_w, box_h], fill=(0,0,0))
                        draw.text((pad_x, pad_y), txt, fill=(255,255,255), font=use_font)
                        images[i] = to_tensor(pil)
                    except Exception as oe:
                        if not _OVERLAY_WARNED:
                            print(f"[StyleLearned] WARN: overlay draw failed for image {i}: {oe}")
                            _OVERLAY_WARNED = True
            # Use upgraded URLs if present
            # Use upgraded URLs if any were changed; else fall back to original
            final_urls = upgraded_urls if any(upgraded_urls) else out_urls
            final_ids = ids_found
            return (images, final_urls, final_ids)
        except Exception as e:
            print(f"[StyleLearned] ERROR: {e}")
            raise


NODE_CLASS_MAPPINGS = {
    "StyleSimilarity": StyleSimilarity,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StyleSimilarity": "Style Similarity",
}
