import os
import pathlib
from typing import List
from dotenv import load_dotenv

load_dotenv()


def parse_cors_origins(raw: str | None) -> List[str]:
    if not raw or raw.strip() == "*":
        return ["*"]
    # split comma-separated list
    return [o.strip() for o in raw.split(",") if o.strip()]


class Settings:
    def __init__(self) -> None:
        # ===== CORS =====
        self.CORS_ALLOW_ORIGINS: List[str] = parse_cors_origins(
            os.getenv("CORS_ALLOW_ORIGINS", "*")
        )

        # ===== Data Directories =====
        self.DATA_DIR = pathlib.Path(os.getenv("DATA_DIR", "data"))
        self.IMG_DIR = self.DATA_DIR / os.getenv("IMG_DIR", "images")
        self.EMB_DIR = self.DATA_DIR / os.getenv("EMB_DIR", "embeddings")
        self.IMAGES_JSON = self.DATA_DIR / os.getenv("IMAGES_JSON", "images.json")

        self.IMG_DIR.mkdir(parents=True, exist_ok=True)
        self.EMB_DIR.mkdir(parents=True, exist_ok=True)
        self.IMAGES_JSON.parent.mkdir(parents=True, exist_ok=True)
        if not self.IMAGES_JSON.exists():
            self.IMAGES_JSON.write_text("[]")

        # ===== Gemini Config =====
        self.API_KEY = os.getenv("GOOGLE_API_KEY", "")
        if not self.API_KEY:
            raise RuntimeError("Set GOOGLE_API_KEY in your environment or .env file.")

        self.GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-1.5-flash")
        self.GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
        self.GEMINI_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-1.5-flash")

        self.GEMINI_ENHANCE = os.getenv("GEMINI_ENHANCE", "true").lower() in {
            "1",
            "true",
            "yes",
        }


settings = Settings()
