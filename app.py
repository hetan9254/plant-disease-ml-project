"""Starlette full-stack server and REST API for PlantCare AI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import uvicorn
from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from database import (
    add_scan,
    clear_scans,
    delete_model_payload,
    delete_scan,
    init_db,
    list_scans,
    load_model_payload,
    save_model_payload,
)
from diseases_data import DISEASES, PLANTVILLAGE_META

BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(
    os.environ.get("VERCEL")
    or os.environ.get("VERCEL_ENV")
    or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
)
DEFAULT_DB_PATH = Path("/tmp/plantcare.db") if IS_VERCEL else BASE_DIR / "data" / "plantcare.db"
MODELS_DIR = Path("/tmp/models") if IS_VERCEL else BASE_DIR / "models"
SAVED_MODEL_FILE = MODELS_DIR / "plant-care.json"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def create_app(db_path: Path | None = None, models_dir: Path | None = None) -> Starlette:
    """Create and configure the Starlette full-stack application."""
    resolved_db = Path(db_path or os.environ.get("PLANTCARE_DB") or DEFAULT_DB_PATH)
    resolved_models = Path(models_dir or os.environ.get("PLANTCARE_MODELS_DIR") or MODELS_DIR)
    resolved_model_file = resolved_models / "plant-care.json"
    init_db(resolved_db)

    async def index(_: Request) -> FileResponse:
        return FileResponse(BASE_DIR / "templates" / "index.html")

    async def health(_: Request) -> JSONResponse:
        scans = list_scans(resolved_db)
        saved_model = load_model_payload(resolved_db, "plant-care")
        return JSONResponse(
            {
                "status": "ok",
                "diseasesCount": len(DISEASES),
                "scansCount": len(scans),
                "hasSavedModel": saved_model is not None,
            }
        )

    async def get_diseases(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "diseases": DISEASES,
                "plantVillageMeta": PLANTVILLAGE_META,
            }
        )

    async def get_history(_: Request) -> JSONResponse:
        return JSONResponse({"items": list_scans(resolved_db)})

    async def post_history(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict) or not body.get("disease"):
            return JSONResponse({"error": "Missing required 'disease' field."}, status_code=400)
        item = add_scan(resolved_db, body)
        return JSONResponse({"item": item}, status_code=201)

    async def delete_history_item(request: Request) -> JSONResponse:
        scan_id = request.path_params["scan_id"]
        if not delete_scan(resolved_db, scan_id):
            return JSONResponse({"error": "Scan not found."}, status_code=404)
        return JSONResponse({"deleted": scan_id})

    async def delete_all_history(_: Request) -> JSONResponse:
        count = clear_scans(resolved_db)
        return JSONResponse({"deletedCount": count})

    async def get_saved_model(_: Request) -> JSONResponse:
        payload = load_model_payload(resolved_db, "plant-care")
        if payload is None and resolved_model_file.exists():
            payload = json.loads(resolved_model_file.read_text(encoding="utf-8"))
        if payload is None:
            return JSONResponse({"error": "No saved custom model found."}, status_code=404)
        return JSONResponse(payload)

    async def save_model(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON model payload."}, status_code=400)

        if (
            not isinstance(payload, dict)
            or payload.get("format") != "plantcare-tfjs-v1"
            or not payload.get("modelTopology")
            or not payload.get("weightSpecs")
            or not payload.get("weightDataBase64")
            or not isinstance(payload.get("meta"), dict)
        ):
            return JSONResponse({"error": "Invalid plant-care.json model format."}, status_code=400)

        updated_at = save_model_payload(resolved_db, "plant-care", payload)
        resolved_models.mkdir(parents=True, exist_ok=True)
        resolved_model_file.write_text(json.dumps(payload), encoding="utf-8")
        return JSONResponse({"status": "saved", "updatedAt": updated_at, "file": str(resolved_model_file)})

    async def delete_saved_model(_: Request) -> JSONResponse:
        deleted = delete_model_payload(resolved_db, "plant-care")
        if resolved_model_file.exists():
            resolved_model_file.unlink()
        return JSONResponse({"deleted": deleted})

    async def predict(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("image")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "Missing 'image' file upload."}, status_code=400)

        content_type = (getattr(upload, "content_type", "") or "").lower()
        if content_type and content_type not in ALLOWED_CONTENT_TYPES:
            return JSONResponse({"error": "Unsupported file type. Upload JPG or PNG."}, status_code=400)

        raw = await upload.read()
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            return JSONResponse({"error": "Image must be non-empty and under 5 MB."}, status_code=400)

        try:
            with Image.open(io.BytesIO(raw)) as img:
                rgb = img.convert("RGB").resize((224, 224))
                width, height = rgb.size
        except (UnidentifiedImageError, OSError):
            return JSONResponse({"error": "Could not decode uploaded image."}, status_code=400)

        return JSONResponse(
            {
                "error": (
                    "No server-side Python ML weights are loaded in this environment. "
                    "Use the built-in 38-Class Fruit & Veg AI or Custom Trained Model in the browser."
                ),
                "preprocessedSize": [width, height],
            },
            status_code=501,
        )

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/diseases", get_diseases, methods=["GET"]),
        Route("/api/history", get_history, methods=["GET"]),
        Route("/api/history", post_history, methods=["POST"]),
        Route("/api/history/{scan_id}", delete_history_item, methods=["DELETE"]),
        Route("/api/history", delete_all_history, methods=["DELETE"]),
        Route("/api/models/plant-care", get_saved_model, methods=["GET"]),
        Route("/api/models/plant-care", save_model, methods=["POST"]),
        Route("/api/models/plant-care", delete_saved_model, methods=["DELETE"]),
        Route("/api/predict", predict, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(BASE_DIR / "static")), name="static"),
    ]
    return Starlette(routes=routes)


app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
