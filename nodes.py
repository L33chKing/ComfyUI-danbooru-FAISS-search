import re
import time
import os
import sys
import subprocess
import traceback
import importlib
import csv
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any

# Fix OpenMP conflict before importing any numerical libraries
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# Info-level log; can be silenced via DANBOORU_VERBOSE=0
print("[Danbooru] Applied OpenMP conflict fix")

import numpy as np
import torch
import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Unified dependency installer and utilities

def log_error(context, error, include_traceback=False):
    print(f"[Danbooru] {context}: {error}")
    if include_traceback:
        traceback.print_exc()

def ensure_dependency(package_name, pip_name=None, import_name=None):
    global _DEPENDENCY_CACHE
    try:
        # Return cached module if available
        if package_name in _DEPENDENCY_CACHE:
            return _DEPENDENCY_CACHE[package_name]

        mod_name = import_name or pip_name or package_name
        try:
            module = importlib.import_module(mod_name)
            _DEPENDENCY_CACHE[package_name] = module
            return module
        except Exception:
            # Attempt to install via pip
            pkg_to_install = pip_name or package_name
            print(f"[Danbooru] Installing dependency: {pkg_to_install}")
            # Allow multiple packages in a single string (e.g. "beautifulsoup4 lxml")
            to_install = pkg_to_install.split() if isinstance(pkg_to_install, str) else [pkg_to_install]
            cmd = [sys.executable, "-m", "pip", "install", *to_install]
            try:
                subprocess.check_call(cmd)
            except Exception as e:
                log_error(f"Failed to install {pkg_to_install}", e)
                return None
            # Import after installation
            try:
                module = importlib.import_module(mod_name)
                _DEPENDENCY_CACHE[package_name] = module
                return module
            except Exception as e:
                log_error(f"Failed to import {mod_name} after install", e)
                return None
    except Exception as e:
        log_error("ensure_dependency unexpected error", e, include_traceback=True)
        return None

def parse_danbooru_api_response(data: dict, post_id: Optional[str] = None) -> Optional[dict]:
    """Parse Danbooru API JSON into our common metadata dict.

    Returns None if required fields are missing.
    """
    if not isinstance(data, dict):
        return None

    # Extract post ID if not provided
    if post_id is None:
        post_id = str(data.get("id", "unknown"))

    # Verify we have required fields
    required_fields = ["file_url", "image_width", "image_height"]
    if not all(data.get(field) for field in required_fields):
        return None

    # Extract all tag types for comprehensive tag collection
    all_tags: list[str] = []
    tag_types = [
        "tag_string_general",
        "tag_string_character",
        "tag_string_artist",
        "tag_string_copyright",
        "tag_string_meta",
    ]
    for tag_type in tag_types:
        value = data.get(tag_type)
        if value:
            all_tags.extend(str(value).split())

    return {
        "file_url": data.get("file_url", ""),
        # Include additional size variants if present (may be empty strings)
        "large_file_url": data.get("large_file_url") or "",
        "preview_file_url": data.get("preview_file_url") or "",
        "width": int(data.get("image_width", 0) or 0),
        "height": int(data.get("image_height", 0) or 0),
        "tags": ", ".join(all_tags),
        "post_id": str(post_id),
    }

def download_resource_file(resource_type, filename, description=None):
    """
    Unified function to download resource files from predefined URLs.
    
    Args:
        resource_type: "indexes" or "clip_models"  
        filename: Name of the file to download
        description: Optional description for logging
        
    Returns:
        (success: bool, file_path: Path)
    """
    resource_path = _RESOURCE_PATHS[resource_type] / filename
    
    if resource_path.exists():
        return True, resource_path
        
    url = _RESOURCES[resource_type].get(filename)
    if not url:
        print(f"[Danbooru] ❌ No download URL defined for {filename}")
        return False, resource_path
        
    desc = description or f"{resource_type} file: {filename}"
    success = download_file(url, resource_path, desc)
    if success:
        return True, resource_path
    else:
        print(f"[Danbooru] ❌ Failed to download {filename}")
        return False, resource_path

def resize_image_for_zoom(image, w0, h0, zoom):
    """
    Resize image if larger than zoom parameter, otherwise keep original size.
    
    Args:
        image: PIL Image object
        w0, h0: Original dimensions
        zoom: Maximum size limit
        
    Returns:
        Tuple of (resized_image, (new_width, new_height))
    """
    longest = max(w0, h0)
    if longest > zoom:
        scale = zoom / float(longest)
        new_size = (int(w0 * scale), int(h0 * scale))
        resized_image = image.resize(new_size, Image.Resampling.LANCZOS)
        # Only show resize message if significantly different
        return resized_image, new_size
    else:
        return image, (w0, h0)

# Global constants and utilities

def ensure_dependencies():
    global _FAISS
    
    if _FAISS is None:
        _FAISS = ensure_dependency("FAISS", "faiss-cpu", "faiss")
        if not _FAISS:
            raise ImportError("Failed to install faiss-cpu. Install manually: pip install faiss-cpu")
        print("[Danbooru] ✓ FAISS-CPU ready")
    
    return _FAISS, None

## removed: get_device (unused)

def get_faiss_for_device(device_preference="auto"):
    global _FAISS
    
    # Always use CPU module - GPU acceleration handled at index level
    if _FAISS is None:
        _FAISS = ensure_dependency("FAISS", "faiss-cpu", "faiss")
        if not _FAISS:
            raise ImportError("Failed to install faiss-cpu. Install manually: pip install faiss-cpu")
    
    return _FAISS

# Module-level constants
EMBED_DIM = 1024
_IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Known tags cache (from selected_tags.csv)
_KNOWN_TAGS = None  # set[str] of normalized tag names
_KNOWN_TAGS_INDEX = None  # dict[str,int] name->row index from selected_tags.csv

# Dependency cache
_FAISS = None

# HTTP session for connection pooling
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "Danbooru-FAISS-search-for-ComfyUI"})

# Cache for auth test results to avoid repeated 401 spam: {(username, api_key): bool}
_AUTH_TEST_CACHE: dict[tuple[str, str], bool] = {}

# Verbosity control (set DANBOORU_VERBOSE=0 to quiet info logs)
_VERBOSE = os.environ.get("DANBOORU_VERBOSE", "1") != "0"
_DEBUG_RUN = False  # toggled by node when debug=True

def _info(msg: str):
    if _VERBOSE:
        print(msg)

def _warn(msg: str):
    print(msg)

# Cache for successfully imported dependencies to avoid repeated checks
_DEPENDENCY_CACHE: Dict[str, Any] = {}

# Optional model runtime caches
# Legacy single-model caches (kept for backward compatibility / existing sessions)
_ONNX_SESS = None  # onnxruntime.InferenceSession for SmilingWolf text encoder (optional)
_ONNX_INPUT_INFO: Optional[Dict[str, Any]] = None  # dict with resolved input names and shapes
# Multi-model cache: {model_type: (session, info_dict)} where model_type in {"clip", "siglip"}
_ONNX_MODEL_CACHE: Dict[str, tuple[Any, Dict[str, Any]]] = {}
# Projection/graph removed: no PCA caches

# (no cached local tags map needed)

def make_danbooru_api_request(url, params=None, username="", api_key="", timeout=15):
    """
    Make an authenticated request to the Danbooru API.
    
    Args:
        url: API endpoint URL
        params: Query parameters (optional)
        username: Danbooru username for authentication (optional)
        api_key: Danbooru API key for authentication (optional)
        timeout: Request timeout in seconds
        
    Returns:
        requests.Response object
    """
    # Create a fresh session for optional auth to avoid mutating the global one
    session = requests.Session()
    session.headers.update(_HTTP.headers)

    # Add authentication if provided, but only test once per (username, api_key)
    if username and api_key:
        cache_key = (str(username), str(api_key))
        tested_ok = _AUTH_TEST_CACHE.get(cache_key)
        if tested_ok is None:
            session.auth = (username, api_key)
            try:
                test_response = session.get("https://danbooru.donmai.us/profile.json", timeout=5)
                ok = (test_response.status_code == 200)
                _AUTH_TEST_CACHE[cache_key] = ok
                if not ok:
                    _warn(f"[Danbooru] ⚠️ Authentication failed (HTTP {test_response.status_code}) - using anonymous rate limit")
                    session.auth = None
            except Exception as e:
                _AUTH_TEST_CACHE[cache_key] = False
                _warn(f"[Danbooru] ⚠️ Authentication test failed: {e} - using anonymous rate limit")
                session.auth = None
        elif tested_ok is False:
            # Previously failed auth; don’t log again, just skip auth
            session.auth = None
        else:
            session.auth = (username, api_key)

    # Make the actual request
    return session.get(url, params=params, timeout=timeout)

# Define paths for all resources within our custom node folder
_NODE_DIR = Path(__file__).parent
_RESOURCE_PATHS = {
    "indexes": _NODE_DIR / "danbooru_indexes",
}

# Make sure resource directories exist
for path in _RESOURCE_PATHS.values():
    os.makedirs(path, exist_ok=True)

# Default resource locations to download if needed
_HUGGINGFACE_BASE = "https://huggingface.co/spaces/SmilingWolf"
_RESOURCES = {
    "indexes": {
        "cosine_knn.index": f"{_HUGGINGFACE_BASE}/danbooru2022_embeddings_playground/resolve/main/index/cosine_knn.index",
        "cosine_ids.npy": f"{_HUGGINGFACE_BASE}/danbooru2022_embeddings_playground/resolve/main/index/cosine_ids.npy", 
        "cosine_infos.json": f"{_HUGGINGFACE_BASE}/danbooru2022_embeddings_playground/resolve/main/index/cosine_infos.json",
    }
}

## removed: _ensure_custom_model (unused)

def download_file(url, dest_path, desc=None):
    """Download a file with progress reporting and create parent directories if needed."""
    if dest_path.exists():
        print(f"[Danbooru] ✓ Using existing file: {dest_path}")
        return True
        
    try:
        os.makedirs(dest_path.parent, exist_ok=True)
        display_name = desc or Path(dest_path).name
        url_source = url.split('/')[-2]  # Get the source from URL
        print(f"[Danbooru] ⬇️ Downloading {display_name} from {url_source}")
        
        with requests.get(url, stream=True) as response:
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            total_mb = total_size / (1024 * 1024)
            
            with open(dest_path, 'wb') as file:
                downloaded = 0
                last_reported_percent = 0
                
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)
                        
                        # Progress update - limit updates to avoid console spam
                        if total_size > 0:
                            percent = int((downloaded / total_size) * 100)
                            if percent >= last_reported_percent + 10:  # Back to 10% for more updates
                                downloaded_mb = downloaded / (1024 * 1024)
                                # Use \r to overwrite the same line
                                print(f"\r[Danbooru] ⬇️ {display_name}: {downloaded_mb:.1f}MB / {total_mb:.1f}MB ({percent}%)", end='', flush=True)
                                last_reported_percent = percent
                
                # Print newline after download completes
                print()  # Move to next line after progress is done
                                
        print(f"[Danbooru] ✓ Downloaded {Path(dest_path).name} ({total_mb:.1f}MB)")
        return True
        
    except Exception as e:
        print(f"[Danbooru] ❌ Error downloading {url}: {e}")
        if dest_path.exists():
            os.remove(dest_path)
        return False

## removed: _embed_with_custom_model (no custom image models used)

def _normalize_tag(token: str) -> str:
    """Normalize a user-provided tag token to Danbooru format.

    - Trim whitespace, collapse multiple spaces
    - Replace spaces with underscores
    - Lowercase for matching stability
    """
    token = token.strip()
    if not token:
        return ""
    # Collapse internal whitespace to single space, then replace with underscore
    token = re.sub(r"\s+", " ", token)
    token = token.replace(" ", "_")
    return token.lower()


def _parse_tags_field(tags_field: str) -> list[str]:
    """Parse a comma-separated tag string into normalized Danbooru tags.

    Accepts tags with spaces or underscores (e.g., "reimu hakurei" or "reimu_hakurei").
    """
    if not tags_field:
        return []
    parts = [t for t in (p.strip() for p in tags_field.split(",")) if t]
    return [_normalize_tag(p) for p in parts if _normalize_tag(p)]


def _load_known_tags() -> set:
    """Load known Danbooru tags from selected_tags.csv (cached)."""
    global _KNOWN_TAGS
    if _KNOWN_TAGS is not None:
        return _KNOWN_TAGS
    _KNOWN_TAGS = set()
    try:
        csv_path = _RESOURCE_PATHS["indexes"] / "selected_tags.csv"
        if not csv_path.exists():
            # Not fatal; proceed without known-tag validation
            print("[Danbooru] selected_tags.csv not found; tag validation disabled")
            return _KNOWN_TAGS
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            # Expect columns: tag_id,name,category,count
            for row in reader:
                name = row.get("name")
                if not name:
                    continue
                _KNOWN_TAGS.add(name.strip().lower())
        print(f"[Danbooru] Loaded {len(_KNOWN_TAGS)} known tags from selected_tags.csv")
    except Exception as e:
        print(f"[Danbooru] ⚠️ Failed to load selected_tags.csv: {e}")
    return _KNOWN_TAGS

def _load_known_tags_index() -> tuple[dict, int]:
    """Load name->index mapping from selected_tags.csv. Returns (map, N) where N is number of rows.

    If CSV is missing, returns ({}, 0)."""
    global _KNOWN_TAGS_INDEX
    if _KNOWN_TAGS_INDEX is not None:
        # Derive N from max index + 1
        try:
            n = max(_KNOWN_TAGS_INDEX.values()) + 1 if _KNOWN_TAGS_INDEX else 0
        except Exception:
            n = 0
        return _KNOWN_TAGS_INDEX, n
    mapping = {}
    n = 0
    try:
        csv_path = _RESOURCE_PATHS["indexes"] / "selected_tags.csv"
        if not csv_path.exists():
            return {}, 0
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            # Preserve file order as index
            idx = 0
            for row in reader:
                name = (row.get("name") or "").strip().lower()
                if not name:
                    continue
                mapping[name] = idx
                idx += 1
            n = idx
        _KNOWN_TAGS_INDEX = mapping
    except Exception as e:
        print(f"[Danbooru] ⚠️ Failed to load tag index mapping: {e}")
        mapping, n = {}, 0
    return mapping, n

# Cached IDF weights for tags (computed from selected_tags.csv 'count' column)
_TAG_IDF_WEIGHTS: dict | None = None

def _load_tag_idf_weights() -> dict:
    """Load per-tag IDF-like weights from selected_tags.csv counts (cached).

    idf(tag) = log((N + 1) / (count + 1)) clamped to [0.3, 2.0].
    If unavailable, returns empty dict (no weighting).
    """
    global _TAG_IDF_WEIGHTS
    if _TAG_IDF_WEIGHTS is not None:
        return _TAG_IDF_WEIGHTS
    weights: dict[str, float] = {}
    try:
        csv_path = _RESOURCE_PATHS["indexes"] / "selected_tags.csv"
        if not csv_path.exists():
            _TAG_IDF_WEIGHTS = {}
            return _TAG_IDF_WEIGHTS
        max_count = 0
        rows: list[tuple[str, int]] = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("name") or "").strip().lower()
                c = row.get("count")
                try:
                    cnt = int(c) if c is not None and str(c).strip() != "" else 0
                except Exception:
                    cnt = 0
                if name:
                    rows.append((name, cnt))
                    if cnt > max_count:
                        max_count = cnt
        # Avoid degenerate N
        N = max(1000, max_count)
        import math
        for name, cnt in rows:
            idf = math.log((N + 1.0) / (cnt + 1.0))
            # Gentle clamp
            if idf < 0.3:
                idf = 0.3
            elif idf > 2.0:
                idf = 2.0
            weights[name] = float(idf)
        _TAG_IDF_WEIGHTS = weights
    except Exception as e:
        print(f"[Danbooru] ⚠️ Failed to load IDF weights: {e}")
        _TAG_IDF_WEIGHTS = {}
    return _TAG_IDF_WEIGHTS

def _hash_vec_1024(seed_text: str) -> np.ndarray:
    """Create a deterministic 1024-D unit vector from input text using SHA-256.

    We expand the digest to fill 1024 dims by iterative hashing.
    """
    dims = EMBED_DIM
    out = np.zeros((dims,), dtype=np.float32)
    chunk = b""
    counter = 0
    while len(chunk) < dims * 4:  # 4 bytes per float32
        h = hashlib.sha256()
        h.update(seed_text.encode("utf-8"))
        h.update(counter.to_bytes(4, "little", signed=False))
        chunk += h.digest()
        counter += 1
    # Convert bytes to floats in [-0.5, 0.5], then normalize
    arr = np.frombuffer(chunk[: dims * 4], dtype=np.uint32).astype(np.float32)
    # Map uint32 to [-0.5, 0.5] approximately by dividing by 2**32
    arr = (arr / 4294967296.0) - 0.5
    # Small nonlinearity to diversify
    arr = np.tanh(arr * 3.0)
    # Normalize
    norm = float(np.linalg.norm(arr) + 1e-12)
    return (arr / norm).astype(np.float32)


def _normalize_np_1d(x: np.ndarray) -> np.ndarray:
    """Return a 1D float32 unit vector from any array-like input."""
    v = np.asarray(x, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v) + 1e-12)
    return (v / n).astype(np.float32)


def _embed_tags(tags: str, model_type: str = "clip", mode: str = "auto", *, suppress_log: bool = False, collect_info: bool = False, idf_weight_tags: bool = False):

    if not tags or not tags.strip():
        return None
    tag_list = _parse_tags_field(tags)
    if not tag_list:
        return None

    # Validate tags and print debug for unknowns
    known = _load_known_tags()
    if known:
        for original in [t.strip() for t in tags.split(",") if t.strip()]:
            norm = _normalize_tag(original)
            if norm and norm not in known:
                _info(f"[Danbooru] Unknown tag (not in selected_tags.csv): '{original}' -> '{norm}'")

    # Mode controls:
    # - auto: Try ONNX; blend hashing for unknowns; fallback to full hashing
    # - hash_only: Ignore ONNX; always use deterministic hashing
    # - onnx_only: Use ONNX only; return None if not available or no known tags

    mode = (mode or "auto").lower()

    if mode == "hash_only":
        h = np.zeros((EMBED_DIM,), dtype=np.float32)
        wts = _load_tag_idf_weights() if idf_weight_tags else None
        for t in tag_list:
            w = float(wts.get(t, 1.0)) if wts else 1.0
            h += (w * _hash_vec_1024(t))
        if not suppress_log:
            _info(f"[Danbooru] Tag mode=hash_only ({len(tag_list)} tags)")
        vec_out = _normalize_np_1d(h)
        if collect_info:
            return vec_out, {"mode": "hash_only", "tags": len(tag_list)}
        return vec_out

    # Try ONNX-backed text encoder
    vec = _embed_tags_via_onnx(tag_list, model_type=model_type, idf_weight=idf_weight_tags)
    if vec is not None and isinstance(vec, np.ndarray) and vec.shape[-1] == EMBED_DIM:
        if mode == "onnx_only":
            if not suppress_log:
                _info(f"[Danbooru] Tag mode=onnx_only ({len(tag_list)} tags)")
            v = _normalize_np_1d(vec)
            if collect_info:
                return v, {"mode": "onnx_only", "tags": len(tag_list)}
            return v
        # auto: blend in hashed vectors for unknown tags
        unknowns: list[str] = []
        try:
            tag_map, _ = _load_known_tags_index()
            if tag_map:
                for t in tag_list:
                    if t not in tag_map:
                        unknowns.append(t)
        except Exception:
            unknowns = []

        if unknowns:
            h = np.zeros((EMBED_DIM,), dtype=np.float32)
            wts = _load_tag_idf_weights() if idf_weight_tags else None
            for t in unknowns:
                w = float(wts.get(t, 1.0)) if wts else 1.0
                h += (w * _hash_vec_1024(t))
            vec = vec.astype(np.float32).reshape(-1)
            v = _normalize_np_1d(vec + h)
            if not suppress_log:
                _info(f"[Danbooru] Tag mode=auto ONNX+hash (unknown:{len(unknowns)})")
            if collect_info:
                return v, {"mode": "auto ONNX+hash", "tags": len(tag_list), "unknowns": len(unknowns)}
            return v
        else:
            v = _normalize_np_1d(vec)
            if not suppress_log:
                _info(f"[Danbooru] Tag mode=auto ONNX-only ({len(tag_list)} tags)")
            if collect_info:
                return v, {"mode": "auto ONNX-only", "tags": len(tag_list)}
            return v

    if mode == "onnx_only":
        # ONNX failed/unavailable; do not fallback when onnx_only requested
        if not suppress_log:
            _info("[Danbooru] Tag mode=onnx_only but ONNX unavailable or produced no vector")
        return (None, {"mode": "onnx_only", "tags": 0}) if collect_info else None

    # auto fallback: deterministic hashing
    h = np.zeros((EMBED_DIM,), dtype=np.float32)
    wts = _load_tag_idf_weights() if idf_weight_tags else None
    for t in tag_list:
        w = float(wts.get(t, 1.0)) if wts else 1.0
        h += (w * _hash_vec_1024(t))
    if not suppress_log:
        _info(f"[Danbooru] Tag mode=auto fallback: hashed ({len(tag_list)} tags)")
    vec_out = _normalize_np_1d(h)
    if collect_info:
        return vec_out, {"mode": "auto hashed", "tags": len(tag_list)}
    return vec_out

def _load_text_encoder_onnx(model_type: str = "clip"):
    """Load ONNX text encoder session for given model_type ("clip" | "siglip"). Cached per model_type.

    The repository may optionally contain one or both of:
      clip_models/clip_text.onnx
      clip_models/siglip_text.onnx

    If a requested model_type file is missing, returns (None, None).
    """
    global _ONNX_SESS, _ONNX_INPUT_INFO  # ensure declared before any reference/assignment
    model_type = (model_type or "clip").lower().strip()
    # Backward compatibility: if only the legacy single-session cache was populated, reuse it for "clip".
    if model_type == "clip" and _ONNX_SESS is not None and "clip" not in _ONNX_MODEL_CACHE:
        _ONNX_MODEL_CACHE["clip"] = (_ONNX_SESS, _ONNX_INPUT_INFO or {})
    if model_type in _ONNX_MODEL_CACHE:
        return _ONNX_MODEL_CACHE[model_type]
    try:
        fname = "clip_text.onnx" if model_type == "clip" else ("siglip_text.onnx" if model_type == "siglip" else None)
        if not fname:
            return None, None
        model_path = _NODE_DIR / "clip_models" / fname
        if not model_path.exists():
            return None, None
        ort = ensure_dependency("onnxruntime", "onnxruntime", "onnxruntime")
        if not ort:
            _warn("[Danbooru] ⚠️ onnxruntime not available; skipping ONNX text encoder")
            return None, None
        providers = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(model_path), providers=providers)
        inputs = sess.get_inputs()
        info: Dict[str, Any] = {"name_floats": None, "float_dim": None, "model_type": model_type}
        for inp in inputs:
            t = getattr(inp, "type", "")
            if "float" in str(t).lower():
                info["name_floats"] = inp.name
                try:
                    shape = getattr(inp, "shape", None)
                    if isinstance(shape, list) and len(shape) >= 2:
                        info["float_dim"] = shape[1]
                except Exception:
                    pass
                break
        _ONNX_MODEL_CACHE[model_type] = (sess, info)
        # Populate legacy variables for clip for backward compatibility
        if model_type == "clip":
            _ONNX_SESS, _ONNX_INPUT_INFO = sess, info
        _info(f"[Danbooru] ✓ ONNX text encoder loaded: {fname}")
        return sess, info
    except Exception as e:
        _warn(f"[Danbooru] ⚠️ Failed to load ONNX text encoder ({model_type}): {e}")
        return None, None

def _embed_tags_via_onnx(tag_list: list[str], *, model_type: str = "clip", idf_weight: bool = False) -> np.ndarray | None:
    """Attempt to embed tags via ONNX text encoder (float multi-hot only). Returns 1D numpy vector or None."""
    try:
        sess, info = _load_text_encoder_onnx(model_type=model_type)
        if sess is None:
            return None
        if not info or not isinstance(info, dict):
            return None
        feed = {}
        # Float multi-hot input (SmilingWolf-style tag encoder)
        if info.get("name_floats"):
            name = info["name_floats"]
            tag_map, n_tags = _load_known_tags_index()
            if n_tags <= 0:
                # Cannot build multi-hot without selected_tags.csv
                return None
            vec = np.zeros((1, n_tags), dtype=np.float32)
            wts = _load_tag_idf_weights() if idf_weight else None
            for t in tag_list:
                idx = tag_map.get(t)
                if idx is not None:
                    if wts and t in wts:
                        vec[0, idx] = float(wts[t])
                    else:
                        vec[0, idx] = 1.0
            # If all zeros (no known tags), bail to fallback
            if float(np.sum(vec)) <= 0:
                return None
            feed[name] = vec
        else:
            # No supported float input; skip
            return None
        outputs = sess.run(None, feed)
        if not outputs:
            return None
        out = outputs[0]
    # Accept common shapes: (1, EMBED_DIM) or (1, 77, EMBED_DIM)
        if isinstance(out, list):
            out = np.asarray(out)
        if out.ndim == 2:
            vec = out[0]
        elif out.ndim == 3:
            # Use first token (CLS) representation
            vec = out[0, 0]
        else:
            return None
        if vec.shape[-1] != EMBED_DIM:
            # Dimension mismatch with FAISS index
            _warn(f"[Danbooru] ⚠️ ONNX text embedding dim {vec.shape[-1]} != {EMBED_DIM}; ignoring")
            return None
        return vec.astype(np.float32)
    except Exception as e:
        print(f"[Danbooru] ⚠️ ONNX tag embedding failed: {e}")
        return None

def ensure_faiss_index():
    """
    Make sure we have the required FAISS index files.
    Downloads if missing. Returns (success, index_path, ids_path) tuple.
    """
    # Try to get essential files
    essential_files = [
        ("cosine_knn.index", "FAISS index file"),
        ("cosine_ids.npy", "FAISS IDs file")
    ]
    
    paths = {}
    all_success = True
    
    for filename, description in essential_files:
        success, file_path = download_resource_file("indexes", filename, description)
        paths[filename] = file_path
        all_success = all_success and success
    
    # Optional file (download but don't fail if missing)
    download_resource_file("indexes", "cosine_infos.json", "FAISS infos file")
    
    if all_success:
        return True, paths["cosine_knn.index"], paths["cosine_ids.npy"]
    else:
        print(f"[Danbooru] ❌ Failed to download essential index files")
        return False, None, None

def create_placeholder_image(zoom, post_id="unknown"):
    """Create a placeholder image for error cases."""
    image_ = Image.new("RGB", (zoom, zoom), (0, 0, 0))
    return to_tensor(image_), "", str(post_id), zoom, zoom

def to_tensor(img):
    """
    Convert PIL → (1, H, W, C) torch float32 tensor, values in [0, 1].
    ComfyUI expects this exact layout.
    """
    return torch.from_numpy(np.asarray(img, np.float32) / 255.0).unsqueeze(0)

def combine_embeddings(pos_img_embs, pos_tags_embs, neg_img_embs, neg_tags_embs, 
                     image_weight=1.0, tag_weight=1.0, device_preference="auto", combine_strategy: str = "balanced_diff", *,
                     normalize_before_diff: bool = True,
                     tag_new_info_only: bool = False, reduce_negative_overlap: bool = False):
    """
    Combines positive and negative embeddings using proper vector arithmetic.
    
    Args:
        pos_img_embs: Positive image embeddings (numpy array)
        pos_tags_embs: Positive tag embeddings (numpy array) 
        neg_img_embs: Negative image embeddings (numpy array)
        neg_tags_embs: Negative tag embeddings (numpy array)
        image_weight: Weight for image influence (applied before combination)
        tag_weight: Weight for tag influence (applied before combination)
        device_preference: Device preference for FAISS operations
        
    Returns:
        Combined embedding ready for FAISS search
    """
    # Import faiss for L2 normalization with device support
    faiss = get_faiss_for_device(device_preference)
    if not faiss:
        raise ImportError("FAISS is required for embedding combination")

    # Helper to ensure 2D for faiss ops
    def _as2d(x: np.ndarray) -> np.ndarray:
        return x if x.ndim == 2 else x.reshape(1, -1)

    # Optionally orthogonalize tag vectors against an image basis to reduce double-counting
    def _orthogonalize(vec2d: np.ndarray, basis2d: np.ndarray) -> np.ndarray:
        try:
            if vec2d is None or basis2d is None:
                return vec2d
            if np.allclose(vec2d, 0) or np.allclose(basis2d, 0):
                return vec2d
            v = _as2d(vec2d).astype(np.float32)
            b = _as2d(basis2d).astype(np.float32)
            coeff = float(np.dot(v.flatten(), b.flatten()))
            v_perp = v - (coeff * b)
            faiss.normalize_L2(v_perp)
            return v_perp if vec2d.ndim == 2 else v_perp.flatten()
        except Exception:
            return vec2d

    # Optional: use only new tag info per-side (replaces tag_orth_boost behavior)
    if tag_new_info_only:
        # Pick positive image as basis, fallback to negative image
        basis = None
        if pos_img_embs is not None and not np.allclose(pos_img_embs, 0):
            basis = pos_img_embs
        elif neg_img_embs is not None and not np.allclose(neg_img_embs, 0):
            basis = neg_img_embs
        if basis is not None:
            if pos_tags_embs is not None and not np.allclose(pos_tags_embs, 0):
                pos_tags_embs = _orthogonalize(pos_tags_embs, basis)
            if neg_tags_embs is not None and not np.allclose(neg_tags_embs, 0):
                neg_tags_embs = _orthogonalize(neg_tags_embs, basis)

    # Choose strategy (support legacy names and new modes)
    # Accept both legacy keys and user-friendly labels from the UI
    label = (combine_strategy or "balanced_diff").strip().lower()
    # Map friendly UI labels and legacy names to internal strategies
    if label in ("balanced", "balanced_diff", "default", "standard", "posneg_norm_diff",
                 "balanced (sum positives, subtract negatives)"):
        strategy = "balanced_diff"
    elif label in ("stepwise de-overlap", "stepwise_deoverlap", "sequential", "sequential_diff",
                   "stepwise (add positives, remove negatives with de-overlap)"):
        strategy = "stepwise_deoverlap"
    else:
        strategy = label
    # Legacy aliases mapping
    if strategy in ("default", "standard", "posneg_norm_diff", "old_mode", "consensus", "neg_orth", "tag_orth_boost", "plain_diff", "sequential"):
        # Map legacy names: keep behavior via toggles and the two core modes
        if strategy in ("sequential", "sequential_diff"):
            strategy = "stepwise_deoverlap"
        else:
            strategy = "balanced_diff"

    # Shared pre-mix
    Pi = image_weight * pos_img_embs
    Pt = tag_weight * pos_tags_embs
    Ni = image_weight * neg_img_embs
    Nt = tag_weight * neg_tags_embs


    if strategy in ("stepwise_deoverlap",):
        # Sequentially add pos components and subtract neg components, orthogonalizing each step to reduce overlap
        def _orth_step(base: np.ndarray, add: np.ndarray, sign: float, w: float) -> np.ndarray:
            if add is None or np.allclose(add, 0):
                return base
            a = add * float(w) * float(sign)
            if base is None or np.allclose(base, 0):
                return a
            proj = (np.dot(a.flatten(), base.flatten()) / (np.dot(base.flatten(), base.flatten()) + 1e-12)) * base
            return base + (a - proj)
        def _norm_like(x: np.ndarray) -> np.ndarray:
            y = _as2d(x).astype(np.float32)
            n = float(np.linalg.norm(y) + 1e-12)
            y = y / n
            return y if (x.ndim == 2) else y.flatten()
        # Initialize with a zero vector of the correct shape
        base_like = pos_img_embs if pos_img_embs is not None else (pos_tags_embs if pos_tags_embs is not None else (neg_img_embs if neg_img_embs is not None else neg_tags_embs))
        if base_like is None:
            # Fallback: zero vector of 1024 dims
            v = np.zeros((1, 1024), dtype=np.float32)
        else:
            v = np.zeros_like(base_like)
        v = _orth_step(v, Pi, +1.0, 1.0); v = _norm_like(v)
        v = _orth_step(v, Pt, +1.0, 1.0); v = _norm_like(v)
        if reduce_negative_overlap:
            # project negatives orthogonal to current positive v
            def _proj_orth(vv, basis):
                if vv is None or basis is None or np.allclose(vv, 0) or np.allclose(basis, 0):
                    return vv
                vv2 = _as2d(vv).astype(np.float32); b2 = _as2d(basis).astype(np.float32)
                coeff = float(np.dot(vv2.flatten(), b2.flatten())) / (float(np.dot(b2.flatten(), b2.flatten())) + 1e-12)
                return (vv2 - coeff * b2) if (vv.ndim == 2) else (vv2 - coeff * b2).flatten()
            Ni2 = _proj_orth(Ni, v); Nt2 = _proj_orth(Nt, v)
        else:
            Ni2, Nt2 = Ni, Nt
        v = _orth_step(v, Ni2, -1.0, 1.0); v = _norm_like(v)
        v = _orth_step(v, Nt2, -1.0, 1.0)
        v2d = _as2d(v).astype(np.float32)
        faiss.normalize_L2(v2d)
        return v2d if (v.ndim == 2) else v2d.flatten()
    # default: balanced_diff
    # Apply optional global negative orthogonalization
    if reduce_negative_overlap:
        def _proj_orth(vv, basis):
            if vv is None or basis is None or np.allclose(vv, 0) or np.allclose(basis, 0):
                return vv
            vv2 = _as2d(vv).astype(np.float32); b2 = _as2d(basis).astype(np.float32)
            coeff = float(np.dot(vv2.flatten(), b2.flatten())) / (float(np.dot(b2.flatten(), b2.flatten())) + 1e-12)
            return (vv2 - coeff * b2) if (vv.ndim == 2) else (vv2 - coeff * b2).flatten()
        pos_mix = Pi + Pt
        Ni = _proj_orth(Ni, pos_mix)
        Nt = _proj_orth(Nt, pos_mix)
    pos = Pi + Pt
    neg = Ni + Nt
    # Always normalize sides before diff (feature flag removed from UI; kept for backward compatibility)
    pos = _as2d(pos); faiss.normalize_L2(pos)
    neg = _as2d(neg); faiss.normalize_L2(neg)
    out = pos - neg
    out2 = _as2d(out).astype(np.float32)
    faiss.normalize_L2(out2)
    return out2 if (out.ndim == 2) else out2.flatten()

def _embed_image_clip(img, model_type: str = "clip", device_preference: str = "auto"):
    """
    Args:
        img: Image to embed (PIL, path, tensor, or batched tensor)
        model_type: Either "clip" or "siglip"  
        device_preference: Device preference (maintained for compatibility)
    """
    # Handle different input types
    try:
        # Accept list/tuple of images and flatten to a list of PIL images
        if isinstance(img, (list, tuple)):
            pil_images = []
            for it in img:
                if isinstance(it, Image.Image):
                    pil_images.append(it.convert("RGB"))
                elif isinstance(it, (str, Path)):
                    pil_images.append(Image.open(it).convert("RGB"))
                elif isinstance(it, torch.Tensor):
                    t = it
                    if t.dim() == 4:  # (B,H,W,C) or (B,C,H,W)
                        # Normalize to (B,H,W,C)
                        if t.shape[1] in (1, 3) and t.shape[-1] not in (1, 3):
                            t = t.permute(0, 2, 3, 1)
                        for i in range(t.shape[0]):
                            arr = t[i].cpu().numpy()
                            if arr.shape[-1] != 3:
                                arr = arr.transpose(1, 2, 0)
                            arr = (arr * 255).astype(np.uint8)
                            pil_images.append(Image.fromarray(arr))
                    elif t.dim() == 3:
                        arr = t.cpu().numpy()
                        if arr.shape[-1] != 3:
                            arr = arr.transpose(1, 2, 0)
                        arr = (arr * 255).astype(np.uint8)
                        pil_images.append(Image.fromarray(arr))
                else:
                    # Unsupported item; skip
                    continue
            if not pil_images:
                raise ValueError("No valid images in list input")
        elif isinstance(img, str) or isinstance(img, Path):
            pil_img = Image.open(img).convert("RGB")
            pil_images = [pil_img]
        elif isinstance(img, torch.Tensor):
            # Convert tensor to PIL
            if img.dim() == 4:  # Batched tensor (B, H, W, C)
                batch_size = img.shape[0]
                pil_images = []
                for i in range(batch_size):
                    single_img = img[i]  # (H, W, C)
                    arr = single_img.cpu().numpy()
                    if arr.shape[2] != 3:  # Make sure it's (H, W, 3)
                        arr = arr.transpose(1, 2, 0)
                    arr = (arr * 255).astype(np.uint8)
                    pil_images.append(Image.fromarray(arr))
                if batch_size > 1:
                    _info(f"[Danbooru] Processing {batch_size} images for embedding")
            elif img.dim() == 3:  # Single tensor (H, W, C)
                arr = img.cpu().numpy()
                if arr.shape[2] != 3:  # Make sure it's (H, W, 3)
                    arr = arr.transpose(1, 2, 0)
                arr = (arr * 255).astype(np.uint8)
                pil_images = [Image.fromarray(arr)]
            else:
                raise ValueError(f"Expected 3D or 4D tensor (H,W,C) or (B,H,W,C), got shape {img.shape}")
        elif isinstance(img, Image.Image):
            pil_images = [img.convert("RGB")]
        else:
            raise TypeError(f"Expected str, Path, tensor or PIL image, got {type(img)}")
    except Exception as e:
        print(f"[Danbooru] ❌ Error processing input image: {e}")
        raise ValueError(f"Failed to process input image: {e}")
    
    # Process each image using SmilingWolf models only
    embeddings = []
    
    for idx, pil_img in enumerate(pil_images):
        # Try wd14-provided embedding first, then deterministic fallback
        try:
            imgutils = ensure_dependency("imgutils", "dghs-imgutils", "imgutils")
            if imgutils:
                try:
                    from imgutils.tagging import wd14
                    try:
                        wd14_emb = wd14.get_wd14_tags(
                            pil_img,
                            model_name="ConvNext",
                            fmt=("embedding",),
                        )
                        if wd14_emb is not None:
                            emb = np.asarray(wd14_emb, dtype=np.float32)
                            if emb.ndim == 2 and emb.shape[0] == 1:
                                emb = emb[0]
                            if emb.ndim == 1 and emb.size == EMBED_DIM:
                                embeddings.append(_normalize_np_1d(emb))
                                continue
                    except Exception:
                        # If direct embedding is not supported, fall through to fallback
                        pass
                except Exception as e:
                    print(f"[Danbooru] wd14 tagging failed: {e}")

            # Deterministic fallback from image stats
            img_resized = pil_img.resize((224, 224), Image.Resampling.LANCZOS)
            img_array = np.array(img_resized, dtype=np.float32) / 255.0
            img_array = (img_array - _IMG_MEAN) / _IMG_STD
            img_array = img_array.transpose(2, 0, 1)
            img_array = np.expand_dims(img_array, 0)

            img_features = np.array([
                float(np.mean(img_array)),
                float(np.std(img_array)),
                float(np.min(img_array)),
                float(np.max(img_array)),
            ], dtype=np.float32)

            image_hash = int(np.sum(img_array * 1000) % 2**31)
            local_rng = np.random.RandomState(image_hash)
            emb = local_rng.normal(0, 0.1, (EMBED_DIM,)).astype(np.float32)
            emb[: len(img_features)] = img_features
            embeddings.append(_normalize_np_1d(emb))
        except Exception as e:
            raise ValueError(f"Failed to create embedding for image {idx+1}: {e}")
    
    if not embeddings:
        raise ValueError("Failed to create embeddings for any input images")
    
    # Average all embeddings if we have multiple
    if len(embeddings) == 1:
        return embeddings[0]
    else:
        # Stack and average
        stacked_embeddings = np.stack(embeddings, axis=0)
        averaged_embedding = np.mean(stacked_embeddings, axis=0)
        # Renormalize after averaging
        averaged_embedding = _normalize_np_1d(averaged_embedding)
        _info(f"[Danbooru] Averaged {len(embeddings)} image embeddings")
        return averaged_embedding

# Shared web scraping and downloading helpers
class DanbooruHelpers:
    # URL patterns and selectors as class constants
    POST_ID_PATTERN = r"/posts/(\d+)"
    IMAGE_SELECTORS = [
        ("main_image", {"id": "image"}, ["data-file-url", "src"]),
        ("view_large", {"id": "post-option-view-large"}, ["href"]),
        ("fit_window", {"class": "fit-window"}, ["src"])
    ]
    
    @staticmethod
    def _extract_post_id(url):
        """Extract post ID from URL"""
        match = re.search(DanbooruHelpers.POST_ID_PATTERN, url)
        return match.group(1) if match else None
    @staticmethod
    def _find_image_url(soup):
        """Find image URL using multiple fallback methods"""
        # Primary strategies
        for method_name, selector, attributes in DanbooruHelpers.IMAGE_SELECTORS:
            if method_name == "view_large":
                li = soup.find("li", selector)
                if li and li.a:
                    url = li.a.get("href")
                    if url:
                        if _DEBUG_RUN:
                            _info(f"[Danbooru] Found image URL via {method_name}")
                        return url
            else:
                img = soup.find("img", selector)
                if img:
                    for attr in attributes:
                        url = img.get(attr)
                        if url:
                            if _DEBUG_RUN:
                                _info(f"[Danbooru] Found image URL via {method_name}")
                            return url

        # Extra fallbacks for older/new layouts
        try:
            # 1) More attributes on #image
            img = soup.find("img", {"id": "image"})
            if img:
                for attr in ["data-large-file-url", "data-original-file-url", "data-highres", "data-raw-url", "src"]:
                    url = img.get(attr)
                    if url:
                        if _DEBUG_RUN:
                            _info("[Danbooru] Found image URL via #image fallback")
                        return url

            # 2) og:image meta
            meta = soup.find("meta", {"property": "og:image"})
            if meta and meta.get("content"):
                if _DEBUG_RUN:
                    _info("[Danbooru] Found image URL via og:image")
                return meta.get("content")

            # 3) link rel=image_src
            link = soup.find("link", rel=lambda v: v and ("image_src" in v if isinstance(v, list) else "image_src" in str(v)))
            if link and link.get("href"):
                if _DEBUG_RUN:
                    _info("[Danbooru] Found image URL via link[rel=image_src]")
                return link.get("href")
        except Exception:
            pass

        return None

    @staticmethod
    def get_post_meta(url: str, api_username="", api_key="", mode: str = "auto"):
        """Extract metadata from a Danbooru post URL.

        mode:
          - 'auto': try API then HTML
          - 'api': API only
          - 'html': HTML only
        """
        post_id = DanbooruHelpers._extract_post_id(url)
        
        # Try API if allowed
        if mode in ("api", "auto") and post_id:
            try:
                api_url = f"https://danbooru.donmai.us/posts/{post_id}.json"
                print(f"[Danbooru] Fetching post metadata via API: {api_url}")
                response = make_danbooru_api_request(api_url, username=api_username, api_key=api_key, timeout=15)
                
                if response.status_code == 200:
                    result = parse_danbooru_api_response(response.json(), post_id)
                    if result:
                        print(f"[Danbooru] ✓ API metadata retrieved for post {post_id}")
                        return result
                    else:
                        print(f"[Danbooru] API response missing required fields, falling back to scraping")
                else:
                    print(f"[Danbooru] API failed (HTTP {response.status_code}), falling back to scraping")
            except Exception as e:
                log_error("API metadata fetch failed, falling back to scraping", e)
            
            if mode == "api":
                # API-only mode should not scrape
                return {
                    "file_url": "",
                    "width": 0,
                    "height": 0,
                    "tags": "",
                    "post_id": post_id or "unknown",
                }

        # HTML mode or fallback
        return DanbooruHelpers._scrape_post_meta(url, post_id)

    @staticmethod
    def _scrape_post_meta(url: str, post_id=None):
        """Scrape post metadata from HTML page as fallback"""
        if _DEBUG_RUN:
            _info(f"[Danbooru] Fetching post metadata via web scraping: {url}")
        bs = ensure_dependency("beautifulsoup4", "beautifulsoup4 lxml", "bs4")
        if not bs:
            raise ImportError("Failed to install beautifulsoup4. Please install manually with 'pip install beautifulsoup4 lxml'")

        try:
            response = _HTTP.get(url, timeout=30)
            if response.status_code != 200:
                raise ValueError(f"HTTP error {response.status_code} when accessing {url}")

            soup = bs.BeautifulSoup(response.text, "lxml")

            # Find image URL
            file_url = DanbooruHelpers._find_image_url(soup)
            if not file_url:
                raise ValueError(f"Could not find image URL at {url}")

            file_url = DanbooruHelpers.absolute(file_url, url)

            # Get image dimensions
            w0, h0 = 0, 0
            size_li = soup.find("li", {"id": "post-info-size"})
            if size_li:
                size_match = re.search(r"(\d+)x(\d+)", size_li.text)
                if size_match:
                    w0, h0 = map(int, size_match.groups())
                    if _DEBUG_RUN:
                        _info(f"[Danbooru] Found image dimensions: {w0}x{h0}")

            # Extract tags
            tags = ""
            ul = soup.find("ul", {"class": "general-tag-list"})
            if ul:
                tag_names = [li.get("data-tag-name") for li in ul.find_all("li", recursive=False) if li.get("data-tag-name")]
                tags = ", ".join(tag_names)
                if _DEBUG_RUN:
                    _info(f"[Danbooru] Found {len(tag_names)} tags via web scraping")

            # Try to find post ID if not provided
            if not post_id:
                meta_tag = soup.find("meta", {"property": "og:url"})
                if meta_tag:
                    url_content = meta_tag.get("content", "")
                    post_match = re.search(r"/posts/(\d+)", url_content)
                    if post_match:
                        post_id = post_match.group(1)
                        if _DEBUG_RUN:
                            _info(f"[Danbooru] Found post ID from meta tag: {post_id}")

            result = {
                "file_url": file_url,
                "width": w0,
                "height": h0,
                "tags": tags,
                "post_id": post_id or "unknown",
            }
            if _DEBUG_RUN:
                _info(f"[Danbooru] Successfully retrieved metadata via web scraping")
            return result

        except Exception as e:
            if _DEBUG_RUN:
                log_error("Web scraping failed", e)
            return {
                "file_url": "",
                "width": 0,
                "height": 0,
                "tags": "",
                "post_id": post_id or "unknown",
            }

    

    @staticmethod
    def absolute(frag, base):
        """Convert a relative URL to absolute"""
        if not frag:
            return None
            
        frag = re.sub(r"\?.+$", "", frag)
        if frag.startswith("//"):
            return "https:" + frag
        if frag.startswith("/"):
            from urllib.parse import urljoin
            return urljoin(base, frag)
        return frag

    @staticmethod
    def download_with_retry(url: str) -> bytes:
        """
        Download an image with retry logic and backoff.
        Returns the downloaded image bytes or raises an exception after all retries fail.
        """
        if not url:
            raise ValueError("No URL provided for download")
            
        # Configure retry settings
        max_retries = 3
        delays = [0, 2, 5]  # seconds to wait between retries
        timeout = 60  # seconds
        
        # Track errors for detailed reporting if all attempts fail
        all_errors = []
        
        for retry in range(max_retries):
            try:
                # Wait if this is a retry
                if retry > 0:
                    wait_time = delays[min(retry, len(delays)-1)]
                    print(f"[Danbooru] Retry {retry}/{max_retries-1}, waiting {wait_time}s before next attempt...")
                    time.sleep(wait_time)
                
                # Attempt download
                if retry == 0:
                    # Only show initial download, not the URL
                    pass  # Silent on first attempt
                else:
                    print(f"[Danbooru] Retry {retry}/{max_retries-1} after {wait_time}s")
                    
                resp = _HTTP.get(url, timeout=timeout)
                
                # Check for HTTP errors
                if not resp.ok:
                    error_msg = f"HTTP error {resp.status_code}"
                    all_errors.append(error_msg)
                    if retry > 0:  # Only show error on retries
                        print(f"[Danbooru] {error_msg}")
                    continue
                
                # Check content length
                content_length = len(resp.content)
                if content_length < 200:  # Too small to be a valid image
                    error_msg = f"Downloaded content too small ({content_length} bytes)"
                    all_errors.append(error_msg)
                    if retry > 0:  # Only show error on retries
                        print(f"[Danbooru] {error_msg}")
                    continue
                
                # Success! No message on success
                return resp.content
                
            except requests.Timeout as e:
                error_msg = f"Timeout after {timeout}s: {str(e)}"
                all_errors.append(error_msg)
                print(f"[Danbooru] {error_msg}")
                
            except requests.RequestException as e:
                error_msg = f"Request error: {str(e)}"
                all_errors.append(error_msg)
                print(f"[Danbooru] {error_msg}")
                
            except Exception as e:
                error_msg = f"Unexpected error: {str(e)}"
                all_errors.append(error_msg)
                print(f"[Danbooru] {error_msg}")
        
        # If we got here, all retries failed
        detailed_errors = "; ".join(all_errors)
        raise RuntimeError(f"Failed to download image after {max_retries} attempts: {detailed_errors}")

    @staticmethod
    def download_images_parallel(image_data_list, zoom, max_workers=4):
        """
        Download multiple images in parallel using ThreadPoolExecutor.
        
        Args:
            image_data_list: List of tuples (post_id, meta_data)
            max_workers: Maximum number of concurrent downloads
            
        Returns:
            List of tuples (success, image_tensor, tags, post_id, width, height, error)
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import io

        def download_single_image(post_id, meta):
            """Download and process a single image. Uses meta['_chosen_url'] when present; otherwise meta['file_url']."""
            try:
                img_url = meta.get("_chosen_url") or meta.get("file_url")
                tag_str = meta.get("tags", "")
                post_id_final = meta.get("post_id", post_id)
                if img_url:
                    img_bytes = DanbooruHelpers.download_with_retry(img_url)
                    image_ = Image.open(io.BytesIO(img_bytes))
                    image_ = image_.convert("RGB")
                    w_final, h_final = (image_.width, image_.height)
                    return (True, to_tensor(image_), tag_str, post_id_final, w_final, h_final, None)
                else:
                    raise ValueError(f"No image URL found for post {post_id}")
            except Exception as e:
                return (False, None, None, post_id, None, None, str(e))

        try:
            mw = int(max_workers)
        except Exception:
            mw = 1
        if mw < 1:
            mw = 1

        with ThreadPoolExecutor(max_workers=mw) as executor:
            future_to_index = {
                executor.submit(download_single_image, post_id, meta): idx
                for idx, (post_id, meta) in enumerate(image_data_list)
            }
            indexed_results: list = [None] * len(image_data_list)
            total = len(image_data_list)
            completed = 0
            ok = 0
            last_print = -1

            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    result = future.result()
                    indexed_results[idx] = result
                    completed += 1
                    ok += 1 if (result and result[0]) else 0
                except Exception:
                    post_id = image_data_list[idx][0]
                    indexed_results[idx] = (False, None, None, post_id, None, None, "exception")
                    completed += 1
                if total > 1:
                    pct = int((completed / total) * 100)
                    if pct != last_print:
                        bar_len = 20
                        filled = int(bar_len * completed / total)
                        bar = "#" * filled + "-" * (bar_len - filled)
                        print(f"\r[Danbooru] Downloads [{bar}] {completed}/{total} OK:{ok} ERR:{completed-ok} ({pct}%)", end="", flush=True)
                        last_print = pct
            if len(image_data_list) > 1:
                print()
            return [r for r in indexed_results if r is not None]

# FAISS search node
class DanbooruLookupAndDownload:
    # Class constants
    CLIP_EMBEDDING_SIZE = 1024
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # Replaced zoom with download_size; kept name alignment with style node
                "download_size": (["preview", "thumbnail", "large", "full"], {"default": "preview", "tooltip": "Image size (preview -> thumbnail -> large -> full) attempts progressively larger variants if available."}),
                "max_images": ("INT", {"default": 4, "min": 1, "max": 50}),
            },
            "optional": {
                "positive_image": ("IMAGE",),
                "negative_image": ("IMAGE",),
                "positive_prompt": ("STRING", {
                    "multiline": True, 
                    "default": "",
                    "tooltip": "Comma-separated tags (e.g. 'touhou, reimu_hakurei') or text description to search for"
                }),
                "negative_prompt": ("STRING", {
                    "multiline": True, 
                    "default": "",
                    "tooltip": "Comma-separated tags (e.g. 'monochrome, sketch') or text description to avoid"
                }),
                "api_username": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "model_type": (["clip", "siglip"], {"default": "clip", "tooltip": "Text/image embedding backbone to use (requires corresponding *_text.onnx for tags)."}),
                "tag_embedding_mode": (["auto", "hash_only", "onnx_only"], {
                    "default": "auto",
                    "tooltip": "How to build tag embeddings: auto (prefer ONNX with fallback), hash_only (deterministic 1024D), onnx_only (real tags only)."
                }),
                "combine_strategy": ([
                    "Balanced",
                    "Stepwise de-overlap",
                ], {
                    "default": "Balanced",
                    "tooltip": "Balanced: normalized side sums diff; Stepwise: sequential de-overlap (orthogonalized sequence)."
                }),
                "tag_new_info_only": ("BOOLEAN", {"default": False, "tooltip": "Use only tag information that is not already present in the image (removes tag components that duplicate the image)."}),
                "reduce_negative_overlap": ("BOOLEAN", {"default": False, "tooltip": "Make negatives ignore what already matches positives (remove negative components that overlap with the positive mix)."}),
                "idf_weight_tags": ("BOOLEAN", {"default": False, "tooltip": "Down-weight very common tags and up-weight rare ones using counts from selected_tags.csv."}),
                "fetch_mode": (["auto", "api", "html"], {"default": "auto", "tooltip": "How to fetch metadata: auto (API then HTML fallback), api only, or html only."}),
                "extra_api_search": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "Additional recovery attempts beyond top count if some posts fail."}),
                "debug": ("BOOLEAN", {"default": False, "tooltip": "Extra debug logging."}),
                "image_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Weight of image embedding in combination."}),
                "tag_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Weight of tag embedding in combination."}),
            }
        }

    # Added URLS output (list) and aggregated IDS output; keep first tag + dims for compatibility
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("IMAGE", "URLS", "IDS", "TAG", "IMG_WIDTH", "IMG_HEIGHT")
    # IMAGE list, URLS list, IDS single aggregated string, rest scalars
    OUTPUT_IS_LIST = (True, True, False, False, False, False)
    FUNCTION = "lookup_and_download"
    CATEGORY = "Danbooru"

    def _search_danbooru_api(self, post_ids=None, tags=None, top_images=1, api_username="", api_key=""):
        """Search Danbooru using their JSON API"""
        if post_ids and len(post_ids) > 0:
            print(f"[Danbooru] Searching Danbooru API with {len(post_ids)} post IDs")
            return [str(id_) for id_ in post_ids]
        elif tags and len(tags.strip()) > 0:
            print(f"[Danbooru] Searching Danbooru API with tags: {tags}")
            try:
                resp = make_danbooru_api_request(
                    "https://danbooru.donmai.us/posts.json",
                    params={"limit": top_images, "tags": tags},
                    username=api_username, api_key=api_key, timeout=30
                )
                resp.raise_for_status()
                data = resp.json()
                return [str(post["id"]) for post in data]
            except Exception as e:
                log_error("Error searching Danbooru API", e)
                return []
        else:
            print(f"[Danbooru] WARNING: No post IDs or tags provided for API search")
            return []

    def _build_tags_query(self, positive_prompt: str, negative_prompt: str) -> str:
        """Build a Danbooru API query string from user prompts using normalized tags."""
        # Accept list inputs (from list-mapping) by joining with commas
        if isinstance(positive_prompt, (list, tuple)):
            positive_prompt = ", ".join([str(x) for x in positive_prompt if x is not None])
        if isinstance(negative_prompt, (list, tuple)):
            negative_prompt = ", ".join([str(x) for x in negative_prompt if x is not None])
        pos_list = _parse_tags_field(positive_prompt or "")
        neg_list = _parse_tags_field(negative_prompt or "")
        parts = []
        parts.extend(pos_list)
        parts.extend([f"-{t}" for t in neg_list])
        return " ".join(parts)


    def _prepare_embeddings(self, positive_image, negative_image, positive_prompt, negative_prompt, model_type, image_weight=1.0, tag_weight=1.0, device_preference="auto", tag_mode: str = "auto", *, idf_weight_tags: bool = False, combine_strategy: str = "balanced_diff"):
        """Prepare embeddings for combination."""
        faiss = get_faiss_for_device(device_preference)
        if not faiss:
            raise ImportError("FAISS is required for embedding normalization")

        output_shape = self.CLIP_EMBEDDING_SIZE
        pos_img_embs = np.zeros((1, output_shape), dtype=np.float32)
        neg_img_embs = np.zeros((1, output_shape), dtype=np.float32)
        pos_tags_embs = np.zeros((1, output_shape), dtype=np.float32)
        neg_tags_embs = np.zeros((1, output_shape), dtype=np.float32)

        # Positive image
        if positive_image is not None:
            try:
                pos_img_embedding = _embed_image_clip(positive_image, model_type, device_preference)
                if pos_img_embedding is not None:
                    pos_img_embs = np.expand_dims(pos_img_embedding, 0)
                    faiss.normalize_L2(pos_img_embs)
            except Exception:
                pass

        # Join list prompts
        if isinstance(positive_prompt, (list, tuple)):
            positive_prompt = ", ".join([str(x) for x in positive_prompt if x is not None])
        if isinstance(negative_prompt, (list, tuple)):
            negative_prompt = ", ".join([str(x) for x in negative_prompt if x is not None])

        pos_tag_info = None
        pos_used_count = 0
        if positive_prompt and str(positive_prompt).strip():
            try:
                _pos_res = _embed_tags(positive_prompt, model_type, mode=tag_mode, suppress_log=True, collect_info=True, idf_weight_tags=bool(idf_weight_tags))
                if isinstance(_pos_res, tuple):
                    pos_text_embedding, pos_tag_info = _pos_res
                else:
                    pos_text_embedding, pos_tag_info = _pos_res, {}
                if isinstance(pos_text_embedding, np.ndarray):
                    pos_tags_embs = np.expand_dims(pos_text_embedding, 0)
                    faiss.normalize_L2(pos_tags_embs)
                    pos_used_count = int((pos_tag_info or {}).get("tags", 0))
            except Exception:
                pass

        # Negative image
        if negative_image is not None:
            try:
                neg_img_embedding = _embed_image_clip(negative_image, model_type, device_preference)
                if neg_img_embedding is not None:
                    neg_img_embs = np.expand_dims(neg_img_embedding, 0)
                    faiss.normalize_L2(neg_img_embs)
            except Exception:
                pass

        neg_tag_info = None
        neg_used_count = 0
        if negative_prompt and str(negative_prompt).strip():
            try:
                _neg_res = _embed_tags(negative_prompt, model_type, mode=tag_mode, suppress_log=True, collect_info=True, idf_weight_tags=bool(idf_weight_tags))
                if isinstance(_neg_res, tuple):
                    neg_text_embedding, neg_tag_info = _neg_res
                else:
                    neg_text_embedding, neg_tag_info = _neg_res, {}
                if isinstance(neg_text_embedding, np.ndarray):
                    neg_tags_embs = np.expand_dims(neg_text_embedding, 0)
                    faiss.normalize_L2(neg_tags_embs)
                    neg_used_count = int((neg_tag_info or {}).get("tags", 0))
            except Exception:
                pass

        if _DEBUG_RUN:
            try:
                def nrm(v):
                    return float(np.linalg.norm(v)) if (v is not None) else 0.0
                print(f"[Danbooru][Debug] Norms pos_img={nrm(pos_img_embs):.3f} pos_tag={nrm(pos_tags_embs):.3f} neg_img={nrm(neg_img_embs):.3f} neg_tag={nrm(neg_tags_embs):.3f}")
            except Exception:
                pass

        return pos_img_embs, pos_tags_embs, neg_img_embs, neg_tags_embs

        
    def _search_faiss_index_with_filter_count(
        self,
        positive_image,
        negative_image,
        positive_prompt,
        negative_prompt,
        model_type,
        top_images,
        api_username="",
        api_key="",
        image_weight=1.0,
        tag_weight=1.0,
        device_preference="auto",
        tag_mode="auto",
        combine_strategy="Balanced",
        debug: bool = False,
        *,
        idf_weight_tags: bool = False,
        tag_new_info_only: bool = False,
        reduce_negative_overlap: bool = False,
        candidate_pool: int | None = None,
    ):
        """Search FAISS index and return (candidate_ids, filtered_count)."""
        faiss = get_faiss_for_device("cpu")
        if not faiss:
            raise ImportError("FAISS is required for index search")

        success, index_path, ids_path = ensure_faiss_index()
        if not success or not index_path or not ids_path:
            raise ValueError("Failed to find or download required index files")

        print("[Danbooru] Loading FAISS index (CPU)")
        id_list = np.load(str(ids_path))
        index = faiss.read_index(str(index_path))

        pos_img_embs, pos_tags_embs, neg_img_embs, neg_tags_embs = self._prepare_embeddings(
            positive_image,
            negative_image,
            positive_prompt,
            negative_prompt,
            model_type,
            image_weight,
            tag_weight,
            device_preference,
            tag_mode,
            idf_weight_tags=bool(idf_weight_tags),
            combine_strategy=combine_strategy,
        )

        has_positive_img = pos_img_embs is not None and not np.allclose(pos_img_embs, 0)
        has_positive_tags = pos_tags_embs is not None and not np.allclose(pos_tags_embs, 0)
        has_negative = not (np.allclose(neg_img_embs, 0) and np.allclose(neg_tags_embs, 0))
        if not has_positive_img and not has_positive_tags and has_negative:
            pos_img_embs = np.zeros((1, self.CLIP_EMBEDDING_SIZE), dtype=np.float32)
            pos_tags_embs = np.zeros((1, self.CLIP_EMBEDDING_SIZE), dtype=np.float32)

        if debug:
            global _DEBUG_RUN
            _DEBUG_RUN = True

        final_embedding = combine_embeddings(
            pos_img_embs,
            pos_tags_embs,
            neg_img_embs,
            neg_tags_embs,
            image_weight,
            tag_weight,
            device_preference,
            combine_strategy,
            normalize_before_diff=True,
            tag_new_info_only=bool(tag_new_info_only),
            reduce_negative_overlap=bool(reduce_negative_overlap),
        )
        if final_embedding.ndim == 1:
            final_embedding = np.expand_dims(final_embedding, 0)

        pool_k = int(candidate_pool) if (candidate_pool is not None and int(candidate_pool) > 0) else int(top_images)
        D, I = index.search(final_embedding, k=max(pool_k, 1))
        candidate_ids = [str(int(pid)) for pid in id_list[I[0]].tolist()]
        filtered_count = 0
        if debug:
            try:
                print(f"[Danbooru][Debug] FAISS distances (top5): {', '.join(f'{x:.4f}' for x in D[0][:5])}")
                print(f"[Danbooru][Debug] Candidates: {len(candidate_ids)}")
            except Exception:
                pass
        return candidate_ids[:pool_k], filtered_count

    def _fetch_post_data(self, post_id, api_username="", api_key="", fetch_mode: str = "auto"):
        """Fetch post data according to fetch_mode: 'api', 'html', or 'auto' (API then fallback)."""
        try:
            if fetch_mode in ("api", "auto"):
                api_url = f"https://danbooru.donmai.us/posts/{post_id}.json"
                resp = make_danbooru_api_request(api_url, username=api_username, api_key=api_key, timeout=15)
                resp.raise_for_status()
                data = resp.json()
                meta = parse_danbooru_api_response(data, post_id)
                if not meta:
                    raise ValueError("API response missing required fields")
                return meta
        except Exception as e:
            if fetch_mode == "api":
                # API only mode: do not fallback
                print(f"[Danbooru] API failed for post {post_id}: {e}")
                return None
            # auto mode: fall through to HTML; html mode: we didn't try API at all
        try:
            if fetch_mode in ("html", "auto"):
                url = f"https://danbooru.donmai.us/posts/{post_id}"
                meta = DanbooruHelpers.get_post_meta(url, api_username, api_key, mode=fetch_mode)
                if meta and meta.get("file_url"):
                    print(f"[Danbooru] ✓ Scraping successful for post {post_id}")
                return meta
        except Exception as e:
            print(f"[Danbooru] HTML scraping failed for post {post_id}: {e}")
            return None

    def lookup_and_download(self, download_size, max_images, positive_image=None, negative_image=None,
                             positive_prompt="", negative_prompt="", api_username="", api_key="",
                             model_type="clip", tag_embedding_mode="auto", combine_strategy="Balanced",
                             tag_new_info_only=False, idf_weight_tags=False,
                             reduce_negative_overlap=False, fetch_mode="auto", extra_api_search=0, debug=False,
                             image_weight=1.0, tag_weight=1.0, max_api_searches=None):
        # NOTE: max_api_searches kept for backward compatibility (ignored if provided). New behavior:
        # attempt_limit = max_images + extra_api_search.
        """Main entry: search FAISS (or API fallback) then download up to max_images preserving ordering."""
        faiss, _ = ensure_dependencies()
        if not faiss:
            raise ImportError("Failed to install faiss-cpu. Please install manually with 'pip install faiss-cpu'")
        top_ids: list[str] = []
        search_method_used = "none"
        filtered_count = 0
        try:
            success, _, _ = ensure_faiss_index()
            if success:
                top_ids, filtered_count = self._search_faiss_index_with_filter_count(
                    positive_image, negative_image, positive_prompt, negative_prompt, model_type, max_images,
                    api_username, api_key, float(image_weight), float(tag_weight), "auto", tag_embedding_mode,
                    combine_strategy, bool(debug), idf_weight_tags=bool(idf_weight_tags),
                    tag_new_info_only=bool(tag_new_info_only),
                    reduce_negative_overlap=bool(reduce_negative_overlap), candidate_pool=int(max_images),
                )
                search_method_used = "faiss"
            else:
                print("[Danbooru] ⚠️ Index missing; falling back to API")
                if positive_prompt or negative_prompt:
                    query = self._build_tags_query(positive_prompt or "", negative_prompt or "")
                    top_ids = self._search_danbooru_api(tags=query, top_images=int(max_images), api_username=api_username, api_key=api_key)
                    search_method_used = "api"
                else:
                    top_ids = []
                    search_method_used = "no_index"
            if not top_ids and search_method_used == "faiss" and (positive_prompt or negative_prompt):
                query = self._build_tags_query(positive_prompt or "", negative_prompt or "")
                print(f"[Danbooru] FAISS empty; API rescue with tags: {query}")
                top_ids = self._search_danbooru_api(tags=query, top_images=int(max_images), api_username=api_username, api_key=api_key)
                if top_ids:
                    search_method_used = "api_rescue"
        except Exception as e:
            log_error("Search pipeline failure", e)
            top_ids = []
            search_method_used = "error"

        # Apply inversion except in hash_only mode (where embeddings are pseudo-random hashes and reversal inverts intent)
        if top_ids and not (isinstance(tag_embedding_mode, str) and tag_embedding_mode.lower() == "hash_only"):
            top_ids = list(reversed(top_ids))

        if not top_ids:
            print("[Danbooru] ❌ All search methods failed, returning placeholder")
            ph_img, _, ph_id, ph_w, ph_h = create_placeholder_image(512, post_id="no_results")
            return ([ph_img], [""], "", "", ph_w, ph_h)

        images: list[Any] = []
        tags: list[str] = []
        post_ids: list[str] = []
        img_w: list[int] = []
        img_h: list[int] = []
        attempts = 0
        global _DEBUG_RUN
        _DEBUG_RUN = bool(debug)
        idx = 0
        successes: list[tuple] = []

        def _select_url(meta: dict) -> str:
            if not isinstance(meta, dict):
                return ""
            size = (download_size or "preview").lower()
            full = meta.get("file_url") or ""
            large = meta.get("large_file_url") or ""
            preview = meta.get("preview_file_url") or ""
            # Danbooru does not always expose a true thumbnail distinct from preview in API; treat thumbnail==preview
            if size == "full":
                return full or large or preview
            if size == "large":
                return large or full or preview
            if size == "thumbnail":
                return preview or large or full
            # default preview
            return preview or large or full

        chosen_urls: dict[str, str] = {}

        def _download_batch(batch_items):
            nonlocal successes
            if not batch_items:
                return
            remapped = []
            for post_id, meta in batch_items:
                if meta and _select_url(meta):
                    chosen = _select_url(meta)
                    meta = dict(meta)
                    meta["_chosen_url"] = chosen
                    chosen_urls[str(post_id)] = chosen
                remapped.append((post_id, meta))
            results = DanbooruHelpers.download_images_parallel(remapped, 0, max_workers=min(4, len(remapped)))
            for r in results:
                if r and r[0]:
                    successes.append(r)
                    if len(successes) >= int(max_images):
                        break

        # Attempt budget: baseline = max_images; extra_api_search adds recovery attempts only if failures
        attempt_limit = int(max_images) + int(extra_api_search or 0)
        while len(successes) < int(max_images) and attempts < attempt_limit and idx < len(top_ids):
            needed = int(max_images) - len(successes)
            batch_target = max(1, min(4, needed))
            batch_items = []
            while len(batch_items) < batch_target and attempts < attempt_limit and idx < len(top_ids):
                top_id = top_ids[idx]
                idx += 1
                try:
                    meta = self._fetch_post_data(top_id, api_username, api_key, fetch_mode=fetch_mode)
                    attempts += 1
                    if meta and meta.get("file_url"):
                        batch_items.append((top_id, meta))
                    else:
                        if debug:
                            print(f"[Danbooru][Debug] Skipping post {top_id}: no file_url from {fetch_mode}")
                except Exception as e:
                    attempts += 1
                    log_error(f"Error fetching metadata for post {top_id}", e)
            _download_batch(batch_items)

        if (len(successes) < int(max_images) and attempts < attempt_limit and search_method_used == "faiss" and int(extra_api_search) > 0):
            remaining_allowance = attempt_limit - attempts
            if remaining_allowance > 0:
                try:
                    extra_ids, _ = self._search_faiss_index_with_filter_count(
                        positive_image, negative_image, positive_prompt, negative_prompt, "clip", max_images,
                        api_username, api_key, float(image_weight), float(tag_weight), "auto", tag_embedding_mode,
                        combine_strategy, bool(debug), idf_weight_tags=bool(idf_weight_tags),
                        tag_new_info_only=bool(tag_new_info_only),
                        reduce_negative_overlap=bool(reduce_negative_overlap), candidate_pool=attempt_limit,
                    )
                    base_set = set(top_ids)
                    new_ids = [pid for pid in extra_ids if pid not in base_set]
                    if new_ids:
                        top_ids.extend(new_ids)
                        while len(successes) < int(max_images) and attempts < attempt_limit and idx < len(top_ids):
                            needed = int(max_images) - len(successes)
                            batch_target = max(1, min(4, needed))
                            batch_items = []
                            while len(batch_items) < batch_target and attempts < attempt_limit and idx < len(top_ids):
                                top_id = top_ids[idx]
                                idx += 1
                                try:
                                    meta = self._fetch_post_data(top_id, api_username, api_key, fetch_mode=fetch_mode)
                                    attempts += 1
                                    if meta and meta.get("file_url"):
                                        batch_items.append((top_id, meta))
                                    else:
                                        if debug:
                                            print(f"[Danbooru][Debug] (expand) Skipping post {top_id}: no file_url from {fetch_mode}")
                                except Exception as e:
                                    attempts += 1
                                    log_error(f"Error fetching metadata for post {top_id}", e)
                            _download_batch(batch_items)
                except Exception as e:
                    if debug:
                        print(f"[Danbooru][Debug] Expansion fallback failed: {e}")

        for result in successes[: int(max_images)]:
            success, image_tensor, tag_str, post_id, width, height, error = result
            if success:
                images.append(image_tensor)
                tags.append(tag_str or "")
                post_ids.append(str(post_id))
                img_w.append(width or 0)
                img_h.append(height or 0)

        if not images:
            ph_img, _, ph_id, ph_w, ph_h = create_placeholder_image(512, post_id="no_images")
            images = [ph_img]
            tags = [""]
            post_ids = [str(ph_id)]
            img_w = [ph_w]
            img_h = [ph_h]

        # Aggregate outputs
        first_tag = tags[0] if tags else ""
        aggregated_ids = ", ".join(post_ids) if len(post_ids) > 1 else (post_ids[0] if post_ids else "")
        url_list = []
        for pid in post_ids:
            if pid in chosen_urls and chosen_urls[pid]:
                url_list.append(chosen_urls[pid])
            else:
                url_list.append(f"https://danbooru.donmai.us/posts/{pid}")
        width_out = img_w[0] if img_w else 0
        height_out = img_h[0] if img_h else 0
        return (images, url_list, aggregated_ids, first_tag, width_out, height_out)

    


# Simple node to fetch a single Danbooru post by URL
class GetDanbooru:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"multiline": False, "default": "", "tooltip": "Danbooru post URL (e.g. https://danbooru.donmai.us/posts/1234567)"}),
                "zoom": ("INT", {"default": 512, "min": 64, "max": 8192}),
            },
            "optional": {
                "api_username": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "fetch_mode": (["auto", "api", "html"], {"default": "auto", "tooltip": "How to fetch metadata: auto (API then HTML fallback), api only, or html only."}),
                "debug": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("IMAGE", "TAG", "POST_ID", "IMG_WIDTH", "IMG_HEIGHT")
    OUTPUT_IS_LIST = (False, False, False, False, False)
    FUNCTION = "get_by_url"
    CATEGORY = "Danbooru"

    def get_by_url(self, url, zoom, api_username="", api_key="", fetch_mode="auto", debug=False):
        global _DEBUG_RUN
        _DEBUG_RUN = bool(debug)

        try:
            if not url or not isinstance(url, str):
                return create_placeholder_image(int(zoom) if zoom else 512, post_id="invalid_url")

            meta = DanbooruHelpers.get_post_meta(url, api_username, api_key, mode=fetch_mode or "auto")
            post_id = (meta or {}).get("post_id") or DanbooruHelpers._extract_post_id(url) or "unknown"
            if not meta or not meta.get("file_url"):
                if debug:
                    print(f"[Danbooru][Debug] No file_url from {fetch_mode}; returning placeholder for {post_id}")
                return create_placeholder_image(int(zoom) if zoom else 512, post_id=post_id)

            try:
                img_bytes = DanbooruHelpers.download_with_retry(meta["file_url"])
            except Exception as e:
                log_error(f"Download failed for post {post_id}", e)
                return create_placeholder_image(int(zoom) if zoom else 512, post_id=post_id)

            try:
                import io
                image_ = Image.open(io.BytesIO(img_bytes))
                image_, new_size = resize_image_for_zoom(image_, int(meta.get("width") or 0), int(meta.get("height") or 0), int(zoom))
                image_ = image_.convert("RGB")
                return (to_tensor(image_), meta.get("tags", ""), str(post_id), int(new_size[0]), int(new_size[1]))
            except Exception as e:
                log_error(f"Image decode failed for post {post_id}", e)
                return create_placeholder_image(int(zoom) if zoom else 512, post_id=post_id)
        except Exception as e:
            log_error("GetDanbooru unexpected error", e, include_traceback=True)
            return create_placeholder_image(int(zoom) if zoom else 512, post_id="error")


# Utility node to clean and format tag strings
class TagPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tags": ("STRING", {"multiline": True, "default": "", "tooltip": "Comma-separated tags or free text"}),
            },
            "optional": {
                "normalize": ("BOOLEAN", {"default": True, "tooltip": "Lowercase, replace spaces with underscores"}),
                "dedupe": ("BOOLEAN", {"default": True, "tooltip": "Remove duplicate tags (keeps first)"}),
                "sort": ("BOOLEAN", {"default": False, "tooltip": "Sort tags alphabetically"}),
                "max_tags": ("INT", {"default": 0, "min": 0, "max": 2048, "tooltip": "0 = unlimited; otherwise take first N after processing"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("TAGS",)
    FUNCTION = "process"
    CATEGORY = "Danbooru"

    def process(self, tags: str, normalize: bool = True, dedupe: bool = True, sort: bool = False, max_tags: int = 0):
        try:
            raw = tags or ""
            # Parse
            if normalize:
                items = _parse_tags_field(raw)
            else:
                parts = [t for t in (p.strip() for p in raw.split(",")) if t]
                items = parts

            # Dedupe preserving order
            if dedupe and items:
                seen = set()
                ordered = []
                for t in items:
                    key = t.lower() if normalize else t
                    if key in seen:
                        continue
                    seen.add(key)
                    ordered.append(t)
                items = ordered

            # Sort if requested
            if sort and items:
                items = sorted(items, key=lambda x: x.lower())

            # Limit count
            if isinstance(max_tags, int) and max_tags and max_tags > 0:
                items = items[:max_tags]

            out = ", ".join(items)
            return (out,)
        except Exception as e:
            log_error("TagPrompt failed", e)
            return ("",)
