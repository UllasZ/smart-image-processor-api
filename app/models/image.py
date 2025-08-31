from pydantic import BaseModel, Field
from typing import List, Optional

class UploadResponse(BaseModel):
    ids: List[str]

class ImageRef(BaseModel):
    id: str
    file_name: str
    file_path: str
    embedding_path: Optional[str] = None
    caption: Optional[str] = None
    tags: Optional[List[str]] = None
    exif: Optional[dict] = None

class SummariseRequest(BaseModel):
    ids: List[str] = Field(min_length=1)

class SummariseItem(BaseModel):
    id: str
    caption: Optional[str]
    tags: List[str] = Field(default_factory=list)
    technical: dict = Field(default_factory=dict)

class SummariseResponse(BaseModel):
    items: List[SummariseItem]
    combined_summary: Optional[str] = None

class CompareRequest(BaseModel):
    ids: List[str] = Field(min_length=2, max_length=10)

class PairwiseSimilarity(BaseModel):
    a: str; b: str; cosine: float

class CompareResponse(BaseModel):
    overview: str
    similarities: List[str]
    differences: List[str]
    pairwise: List[PairwiseSimilarity]
