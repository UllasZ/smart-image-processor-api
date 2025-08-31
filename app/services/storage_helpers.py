import os, json, tempfile
from typing import List, Dict
from fastapi import HTTPException
import mimetypes

from app.config import settings
from app.models.image import ImageRef



def _load_all() -> List[Dict]:
    """Return list from images.json; if the file missing/empty/invalid, reset to [] and return []."""
    try:
        # if not settings.IMAGES_JSON.exists() or settings.IMAGES_JSON.stat().st_size == 0:
        if not settings.IMAGES_JSON.exists():
            _save_all([])  # create/reset
            return []

        with open(settings.IMAGES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        # if somehow it's not a list, fix it
        _save_all([])
        return []
    except Exception:
        # corrupted JSON → reset
        _save_all([])
        return []

def _save_all(items: List[Dict]) -> None:
    """Atomic write to avoid partial/corrupted files."""
    settings.IMAGES_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(items, indent=2, ensure_ascii=False)

    # write to a temp file in the same dir, then replace
    with tempfile.NamedTemporaryFile("w", delete=False, dir=str(settings.IMAGES_JSON.parent), encoding="utf-8") as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    os.replace(tmp_path, settings.IMAGES_JSON)  # atomic on POSIX/macOS

def upsert_ref(ref: ImageRef) -> None:
    items = _load_all()
    # items = [r for r in items if r.get("id") != ref.id] + [ref.model_dump()]

    new_items = []
    for r in items:
        if r.get("id") != ref.id:
            new_items.append(r)

    new_items.append(ref.model_dump())



    _save_all(new_items)

def get_refs(ids: List[str]) -> List[ImageRef]:
    m = {r["id"]: r for r in _load_all()}
    missing = [i for i in ids if i not in m]
    if missing:
        raise HTTPException(404, f"Unknown image ids: {', '.join(missing)}")
    return [ImageRef(**m[i]) for i in ids]

def list_all_refs() -> List[ImageRef]:
    result = []
    for r in _load_all():
        result.append(ImageRef(**r))
    return result

def get_ref(image_id: str) -> ImageRef:
    m = dict()
    for r in _load_all():
        m[r["id"]] = r

    rec = m.get(image_id)

    if not rec:
        raise HTTPException(404, f"Unknown image id: {image_id}")

    return ImageRef(**rec)

def _guess_mimetype(path: str) -> str:
    mt, _ = mimetypes.guess_type(path)
    return mt or "application/octet-stream"

