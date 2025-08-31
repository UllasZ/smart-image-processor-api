import uuid, pathlib
from typing import List
from fastapi import UploadFile, File, HTTPException, APIRouter
from fastapi.responses import FileResponse

from app.config import settings
from app.models.image import ImageRef, UploadResponse, SummariseRequest, SummariseResponse, SummariseItem, \
    CompareResponse, CompareRequest, PairwiseSimilarity
from app.services.embedding_service import embed_text_to_npy, gemini_describe, _pil_from_path, read_exif, load_vec, \
    cosine
from app.services.enhance_reponse_service import enhance_summary_with_gemini, enhance_compare_with_gemini
from app.services.storage_helpers import list_all_refs, get_ref, _guess_mimetype, get_refs, upsert_ref

import google.generativeai as genai


# Configure Gemini (read once at startup)
genai.configure(api_key=settings.API_KEY)

router = APIRouter(prefix="/images", tags=["Image Insights"])

@router.get("/", response_model=List[ImageRef])
async def list_images(offset: int = 0, limit: int = 100):
    refs = list_all_refs()
    return refs[offset: offset + limit]

@router.get("/{image_id}", response_model=ImageRef)
async def get_image_meta(image_id: str):
    return get_ref(image_id)

@router.get("/{image_id}/view")
async def view_image(image_id: str):
    ref = get_ref(image_id)
    path = ref.file_path
    try:
        media_type = _guess_mimetype(path)
        # FileResponse sets Content-Disposition inline by default
        return FileResponse(path=path, media_type=media_type, filename=ref.file_name)

    except FileNotFoundError:
        raise HTTPException(404, f"File not found for image id: {image_id}")

@router.get("/{image_id}/download")
async def download_image(image_id: str):
    ref = get_ref(image_id)
    path = ref.file_path
    try:
        media_type = _guess_mimetype(path)
        # Force attachment
        headers = {"Content-Disposition": f'attachment; filename="{ref.file_name}"'}
        return FileResponse(path=path, media_type=media_type, filename=ref.file_name, headers=headers)
    except FileNotFoundError:
        raise HTTPException(404, f"File not found for image id: {image_id}")


@router.post("/upload", response_model=UploadResponse)
async def upload_images(files: List[UploadFile] = File(...)):

    ids: List[str] = []

    for f in files:
        image_id = str(uuid.uuid4())

        ext = pathlib.Path(f.filename).suffix.lower() or ".jpg"

        img_path = settings.IMG_DIR / f"{image_id}{ext}"

        with open(img_path, "wb") as out:
            out.write(await f.read())

        exif = read_exif(str(img_path))

        pil_from_path = _pil_from_path(str(img_path))

        meta = gemini_describe(pil_from_path)

        caption = meta["caption"]
        tags = meta["tags"]

        # Embedding from caption
        emb_path = settings.EMB_DIR / f"{image_id}.npy"

        emb_path_str = embed_text_to_npy(caption, emb_path)

        # Save reference
        ref = ImageRef(
            id=image_id,
            file_name=img_path.name,
            file_path=str(img_path),
            embedding_path=emb_path_str,
            caption=caption,
            tags=tags,
            exif=exif
        )
        upsert_ref(ref)

        ids.append(image_id)

    return UploadResponse(ids=ids)

@router.post("/:summarise", response_model=SummariseResponse)
async def summarise(req: SummariseRequest):
    refs = get_refs(req.ids)
    items = [
        SummariseItem(
            id=r.id,
            caption=r.caption or "",
            tags=r.tags or [],
            technical={"exif": r.exif or {}}
        )
        for r in refs
    ]

    # baseline: common + unique tags
    tag_sets = [set(i.tags) for i in items]
    common = sorted(list(set.intersection(*tag_sets))) if tag_sets else []
    unique_lines = []
    for it in items:
        uniq = sorted(list(set(it.tags) - set(common)))[:5]
        if uniq:
            unique_lines.append(f"{it.id}: " + ", ".join(uniq))
    baseline = "Common: " + (", ".join(common) if common else "none")
    if unique_lines:
        baseline += ". Differences: " + "; ".join(unique_lines)

    # enhance with Gemini (markdown), fall back to baseline
    combined_md = enhance_summary_with_gemini(items, baseline)

    return SummariseResponse(items=items, combined_summary=combined_md)


@router.post("/:compare", response_model=CompareResponse)
async def compare(req: CompareRequest):
    refs = get_refs(req.ids)
    vecs = {r.id: load_vec(r.embedding_path) for r in refs}

    # pairwise cosine
    pairs: List[PairwiseSimilarity] = []
    ids = req.ids
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            c = cosine(vecs[a], vecs[b])
            pairs.append(PairwiseSimilarity(a=a, b=b, cosine=c))
    avg = sum(p.cosine for p in pairs) / (len(pairs) or 1)

    # similarities/differences from tags (lists stay as-is)
    tags = {r.id: set((r.tags or [])) for r in refs}
    common = sorted(list(set.intersection(*tags.values()))) if tags else []
    similarities = common[:10]

    differences = []
    universe = sorted(list(set().union(*tags.values()))) if tags else []
    for t in universe:
        present = [k for k, v in tags.items() if t in v]
        if 0 < len(present) < len(tags):
            differences.append(f"{t}: only in {present}")
        if len(differences) >= 10:
            break

    baseline_overview = f"Average cosine similarity: {avg:.3f} across {len(pairs)} pairs."

    # build SummariseItem list for the enhancer (reuse struct)
    items = [
        SummariseItem(
            id=r.id,
            caption=r.caption or "",
            tags=r.tags or [],
            technical={"exif": r.exif or {}}
        )
        for r in refs
    ]
    enhanced_overview = enhance_compare_with_gemini(
        items=items,
        baseline_overview=baseline_overview,
        pairwise=pairs,
        common_tags=similarities,
        diff_lines=differences,
    )

    return CompareResponse(
        overview=enhanced_overview,
        similarities=similarities,
        differences=differences,
        pairwise=pairs
    )
