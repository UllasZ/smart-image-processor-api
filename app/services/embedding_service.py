import json
import io
import pathlib
from typing import Dict

from PIL import Image
import numpy as np

import google.generativeai as genai

from app.config import settings

# Configure Gemini (read once at startup)
genai.configure(api_key=settings.API_KEY)



def embed_text_to_npy(text: str, out_path: pathlib.Path) -> str:
    """
    Use Gemini text embeddings for a compact vector. Store to .npy.
    """
    text = (text or "").strip() or "image"

    emb = genai.embed_content(model=settings.GEMINI_EMBED_MODEL, content=text)

    vec = np.array(emb["embedding"], dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, vec)
    return str(out_path)

def load_vec(path: str) -> np.ndarray:
    return np.load(path)

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)

# ====== EXIF (cheap) ======
def read_exif(path: str) -> dict:
    try:
        img = Image.open(path)
        exif = getattr(img, "_getexif", lambda: None)() or {}
        w, h = img.size
        info = {"width": w, "height": h}
        # keep only a few exif keys
        for k, v in (exif or {}).items():
            # 271=Make, 272=Model, 306=DateTime
            if k in (271, 272, 306):
                info[str(k)] = str(v)
        return info
    except Exception:
        return {}

def _pil_from_path(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def gemini_describe(image: Image.Image) -> Dict:
    """
    Ask Gemini to return structured JSON: caption + tags (5–10).
    """
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    model = genai.GenerativeModel(settings.GEMINI_VISION_MODEL)

    prompt = (
        "You are an image analyst. "
        "Return STRICT JSON with keys: caption (concise), tags (array of 5-10 short, lowercase tags). "
        "Do not include any extra text."
    )

    # Ask for JSON directly
    resp = model.generate_content(
        [{"mime_type": "image/png", "data": buf.getvalue()}, prompt],
        generation_config={"response_mime_type": "application/json"}
    )
    try:
        data = json.loads(resp.text)

        caption = str(data.get("caption", "")).strip()

        tags = data.get("tags", [])

        if not isinstance(tags, list):
            tags = []

        tags = [str(t).lower().strip() for t in tags if str(t).strip()]

        return {"caption": caption, "tags": tags[:10]}

    except Exception:
        # Fallback: plain text → make something reasonable
        txt = (resp.text or "").strip()
        if not txt:
            return {"caption": "image", "tags": []}
        # naive tags from text
        words = [w.strip(",.?!;:()[]{}").lower() for w in txt.split()]
        tags = [w for w in words if w.isalpha() and 3 < len(w) <= 16][:10]
        return {"caption": txt.split("\n")[0][:120], "tags": tags}
