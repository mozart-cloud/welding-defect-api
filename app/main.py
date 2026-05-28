from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import get_session, predict


app = FastAPI(title="Welding Defect Classifier", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/tiff"}
STATIC_DIR = Path(__file__).parent.parent / "static"


@app.on_event("startup")
def warmup() -> None:
    get_session()
    print("Model loaded and ready")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Tipe file tidak didukung: {file.content_type}. "
                "Gunakan PNG/JPG/BMP/TIFF."
            ),
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File kosong.")

    try:
        return predict(image_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal memproses gambar: {exc}",
        ) from exc


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
