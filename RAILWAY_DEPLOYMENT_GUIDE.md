# Welding Defect Classifier — Railway Deployment Guide

Panduan lengkap deploy model klasifikasi defect radiografi welding (EfficientNet-B3 → ONNX) sebagai web app di Railway. Dipakai sebagai blueprint untuk vibe coding di VSCode.

---

## 1. Spesifikasi Model

Detail ini **wajib** dipakai persis di backend agar prediksi konsisten dengan hasil training.

| Item | Nilai |
|------|-------|
| Arsitektur | EfficientNet-B3 |
| File model | `welding_model.onnx` (~43 MB) |
| Input name | `image` |
| Input shape | `[batch, 3, 224, 224]` float32 |
| Output name | `logits` |
| Output shape | `[batch, 4]` |
| Normalisasi mean | `[0.485, 0.456, 0.406]` |
| Normalisasi std | `[0.229, 0.224, 0.225]` |

**Urutan kelas (index output)** — harus persis seperti urutan ImageFolder saat training:

| Index | Folder | Label |
|-------|--------|-------|
| 0 | Difetto1 | Crack |
| 1 | Difetto2 | Porosity |
| 2 | Difetto4 | Lack of Penetration |
| 3 | NoDifetto | No Defect |

**Preprocessing yang harus direplikasi di backend:**
1. Buka gambar, konversi ke RGB
2. Resize ke 224×224
3. Skala piksel ke rentang [0, 1] (bagi 255)
4. Ubah layout HWC → CHW
5. Normalisasi: `(x - mean) / std`
6. Tambahkan dimensi batch

---

## 2. Struktur Project

```
welding-defect-api/
├── app/
│   ├── main.py              # FastAPI backend + inference
│   └── inference.py         # logika load model & preprocessing
├── model/
│   └── welding_model.onnx   # model hasil training (taruh di sini)
├── static/
│   └── index.html           # frontend upload sederhana
├── requirements.txt
├── Dockerfile
├── .gitignore
├── .dockerignore
└── README.md
```

---

## 3. File: `requirements.txt`

```txt
fastapi==0.115.0
uvicorn[standard]==0.30.6
onnxruntime==1.19.2
pillow==10.4.0
numpy==1.26.4
python-multipart==0.0.9
```

> Catatan: pakai `onnxruntime` (CPU), **bukan** `torch`. Jauh lebih ringan (~50 MB vs ~300 MB) dan cukup untuk inference di Railway.

---

## 4. File: `app/inference.py`

Logika inti — load model sekali, preprocessing, dan prediksi.

```python
import io
import numpy as np
import onnxruntime as ort
from PIL import Image
from pathlib import Path

# ── Konfigurasi (harus sama dengan training) ──────────────
MODEL_PATH = Path(__file__).parent.parent / "model" / "welding_model.onnx"
IMG_SIZE   = 224
MEAN       = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD        = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_LABELS = ["Crack", "Porosity", "Lack of Penetration", "No Defect"]
CLASS_CODES  = ["CR", "PO", "LP", "ND"]

# ── Load model sekali saat startup (jangan load per request!) ──
_session = None

def get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1   # hemat RAM di Railway
        _session = ort.InferenceSession(
            str(MODEL_PATH), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    return _session


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Bytes gambar → tensor (1, 3, 224, 224) sesuai training."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32) / 255.0      # [0,1], HWC
    arr = (arr - MEAN) / STD                              # normalisasi
    arr = arr.transpose(2, 0, 1)                          # HWC → CHW
    arr = np.expand_dims(arr, axis=0)                     # tambah batch
    return arr.astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def predict(image_bytes: bytes) -> dict:
    """Prediksi kelas defect dari bytes gambar."""
    tensor  = preprocess(image_bytes)
    session = get_session()

    logits = session.run(None, {"image": tensor})[0][0]
    probs  = softmax(logits)

    top_idx = int(np.argmax(probs))
    return {
        "prediction"     : CLASS_LABELS[top_idx],
        "code"           : CLASS_CODES[top_idx],
        "confidence"     : float(probs[top_idx]),
        "probabilities"  : {
            CLASS_LABELS[i]: float(probs[i]) for i in range(len(CLASS_LABELS))
        },
    }
```

---

## 5. File: `app/main.py`

```python
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from app.inference import predict, get_session

app = FastAPI(title="Welding Defect Classifier", version="1.0")

# CORS — izinkan frontend akses (atur origins sesuai kebutuhan production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/tiff"}


@app.on_event("startup")
def warmup():
    # Load model saat startup biar request pertama tidak lambat
    get_session()
    print("✓ Model loaded & ready")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Tipe file tidak didukung: {file.content_type}. "
                   f"Gunakan PNG/JPG/BMP/TIFF.",
        )
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File kosong.")

    try:
        result = predict(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses gambar: {e}")

    return result


# ── Serve frontend statis ──────────────────────────────────
STATIC_DIR = Path(__file__).parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))
```

---

## 6. File: `static/index.html`

Frontend upload sederhana (drag & drop + preview + hasil prediksi). Tanpa framework, cukup HTML+JS.

```html
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Welding Defect Classifier</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, sans-serif;
      background: #0f172a; color: #e2e8f0;
      min-height: 100vh; display: flex;
      align-items: center; justify-content: center; padding: 20px;
    }
    .card {
      background: #1e293b; border-radius: 16px; padding: 32px;
      max-width: 480px; width: 100%; box-shadow: 0 10px 40px rgba(0,0,0,.4);
    }
    h1 { font-size: 20px; margin-bottom: 4px; }
    p.sub { color: #94a3b8; font-size: 13px; margin-bottom: 24px; }
    .drop {
      border: 2px dashed #475569; border-radius: 12px; padding: 40px 20px;
      text-align: center; cursor: pointer; transition: .2s;
    }
    .drop:hover, .drop.over { border-color: #38bdf8; background: #0f172a; }
    .drop input { display: none; }
    #preview { max-width: 100%; border-radius: 10px; margin-top: 16px; display: none; }
    .result { margin-top: 20px; display: none; }
    .pred {
      font-size: 22px; font-weight: 600; margin-bottom: 12px;
      padding: 12px; border-radius: 10px; text-align: center;
    }
    .pred.defect { background: #7f1d1d; color: #fecaca; }
    .pred.ok { background: #14532d; color: #bbf7d0; }
    .bar-row { margin: 6px 0; font-size: 13px; }
    .bar-label { display: flex; justify-content: space-between; margin-bottom: 2px; }
    .bar { height: 8px; background: #334155; border-radius: 4px; overflow: hidden; }
    .bar-fill { height: 100%; background: #38bdf8; border-radius: 4px; transition: width .4s; }
    .loading { text-align: center; color: #94a3b8; margin-top: 16px; display: none; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Welding Defect Classifier</h1>
    <p class="sub">Upload gambar radiografi las untuk deteksi defect</p>

    <label class="drop" id="drop">
      <input type="file" id="file" accept="image/*">
      <div>📁 Klik atau drag gambar ke sini</div>
      <div style="font-size:12px;color:#64748b;margin-top:6px">PNG, JPG, BMP, TIFF</div>
    </label>

    <img id="preview" alt="preview">
    <div class="loading" id="loading">Menganalisis...</div>

    <div class="result" id="result">
      <div class="pred" id="pred"></div>
      <div id="bars"></div>
    </div>
  </div>

  <script>
    const API = "";  // kosong = same origin (Railway)
    const drop = document.getElementById("drop");
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const loading = document.getElementById("loading");
    const result = document.getElementById("result");
    const predEl = document.getElementById("pred");
    const barsEl = document.getElementById("bars");

    ["dragover","dragenter"].forEach(e =>
      drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
    ["dragleave","drop"].forEach(e =>
      drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", ev => {
      if (ev.dataTransfer.files.length) handleFile(ev.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", ev => {
      if (ev.target.files.length) handleFile(ev.target.files[0]);
    });

    async function handleFile(file) {
      preview.src = URL.createObjectURL(file);
      preview.style.display = "block";
      result.style.display = "none";
      loading.style.display = "block";

      const fd = new FormData();
      fd.append("file", file);

      try {
        const res = await fetch(API + "/predict", { method: "POST", body: fd });
        if (!res.ok) throw new Error((await res.json()).detail);
        render(await res.json());
      } catch (err) {
        loading.style.display = "none";
        predEl.textContent = "Error: " + err.message;
        predEl.className = "pred defect";
        result.style.display = "block";
      }
    }

    function render(data) {
      loading.style.display = "none";
      const isDefect = data.code !== "ND";
      predEl.textContent = `${data.prediction} — ${(data.confidence*100).toFixed(1)}%`;
      predEl.className = "pred " + (isDefect ? "defect" : "ok");

      barsEl.innerHTML = "";
      Object.entries(data.probabilities)
        .sort((a,b) => b[1]-a[1])
        .forEach(([label, prob]) => {
          barsEl.innerHTML += `
            <div class="bar-row">
              <div class="bar-label"><span>${label}</span><span>${(prob*100).toFixed(1)}%</span></div>
              <div class="bar"><div class="bar-fill" style="width:${prob*100}%"></div></div>
            </div>`;
        });
      result.style.display = "block";
    }
  </script>
</body>
</html>
```

---

## 7. File: `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /code

# Install dependencies dulu (caching layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh project
COPY . .

# Railway inject PORT lewat env var
ENV PORT=8000
EXPOSE 8000

# Jalankan FastAPI
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

---

## 8. File: `.gitignore`

```gitignore
__pycache__/
*.pyc
.venv/
venv/
.env
.DS_Store
*.pt
```

> Catatan: `*.pt` di-ignore karena tidak dibutuhkan di production (cuma `.onnx` yang dipakai). Tapi **jangan** ignore `*.onnx` — itu wajib ikut ke repo.

---

## 9. File: `.dockerignore`

```dockerignore
__pycache__/
*.pyc
.venv/
venv/
.git/
.gitignore
*.pt
README.md
```

---

## 10. Testing Lokal (sebelum push)

```bash
# 1. Buat virtual env
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan server
uvicorn app.main:app --reload --port 8000

# 4. Buka browser
#    http://localhost:8000          → frontend upload
#    http://localhost:8000/docs     → Swagger API docs (auto dari FastAPI)
```

Test endpoint lewat terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/ke/gambar_test.png"
```

Response yang diharapkan:

```json
{
  "prediction": "Porosity",
  "code": "PO",
  "confidence": 0.987,
  "probabilities": {
    "Crack": 0.004,
    "Porosity": 0.987,
    "Lack of Penetration": 0.006,
    "No Defect": 0.003
  }
}
```

---

## 11. Deploy ke Railway

### Step 1 — Push ke GitHub
```bash
git init
git add .
git commit -m "Initial: welding defect classifier API"
git branch -M main
git remote add origin https://github.com/USERNAME/welding-defect-api.git
git push -u origin main
```

> Pastikan `model/welding_model.onnx` (43 MB) ikut ter-commit. Cek dengan `git ls-files | grep onnx`. File 43 MB masih di bawah limit 100 MB GitHub, jadi aman tanpa Git LFS.

### Step 2 — Buat project di Railway
1. Login ke [railway.com](https://railway.com)
2. **New Project** → **Deploy from GitHub repo**
3. Pilih repo `welding-defect-api`
4. Railway otomatis deteksi `Dockerfile` dan mulai build

### Step 3 — Generate domain publik
1. Buka service → tab **Settings** → **Networking**
2. Klik **Generate Domain**
3. Dapat URL seperti `welding-defect-api-production.up.railway.app`

### Step 4 — Verifikasi
- Buka URL → harus muncul halaman upload
- Buka `URL/health` → harus return `{"status":"ok"}`
- Buka `URL/docs` → Swagger UI untuk test API

---

## 12. Catatan Railway

| Hal | Detail |
|-----|--------|
| Plan minimum | Hobby ($5/bln) — Free tier 0.5 GB RAM terlalu kecil |
| RAM usage | ~400–600 MB saat inference (onnxruntime + model) |
| Port | Railway inject lewat env `PORT` — sudah dihandle di Dockerfile |
| Auto-deploy | Setiap `git push` ke `main` → Railway rebuild otomatis |
| Update model | Replace `model/welding_model.onnx` → commit → push → redeploy |
| Cold start | Request pertama agak lambat (model load) — sudah dihandle warmup di startup |

---

## 13. Troubleshooting

**Build gagal — "No module named app"**
Pastikan struktur folder benar: `app/main.py` dan jalankan dengan `app.main:app` (bukan `main:app`).

**Model not found saat startup**
Cek `model/welding_model.onnx` benar-benar ada di repo: `git ls-files | grep onnx`. Kalau kosong, file ter-ignore atau lupa di-commit.

**Out of Memory (OOM) di Railway**
Pastikan pakai `onnxruntime` bukan `torch` di requirements. Set `intra_op_num_threads=1` (sudah ada di `inference.py`). Upgrade ke Hobby plan kalau masih di Free.

**Prediksi beda dengan hasil Colab**
Cek preprocessing di `inference.py` persis sama: resize 224×224, skala /255, normalisasi mean/std yang sama, urutan kelas Difetto1→Difetto2→Difetto4→NoDifetto.

**CORS error di frontend**
Sudah dihandle dengan `allow_origins=["*"]`. Untuk production sebenarnya, ganti `["*"]` dengan domain spesifik.

---

## 14. Tips Vibe Coding di VSCode

Prompt yang bisa dipakai ke AI assistant (Copilot/Claude) di VSCode:

> "Buatkan struktur project sesuai RAILWAY_DEPLOYMENT_GUIDE.md ini. Mulai dari `app/inference.py`, lalu `app/main.py`, lalu `static/index.html`, `Dockerfile`, `requirements.txt`. Gunakan spesifikasi model dan preprocessing persis seperti di section 1."

Urutan develop yang disarankan:
1. Buat `inference.py` dulu → test lokal dengan script kecil yang load 1 gambar
2. Bungkus dengan `main.py` → test `/predict` lewat `/docs`
3. Tambahkan `static/index.html` → test upload via browser
4. Buat `Dockerfile` → test `docker build` lokal kalau ada Docker
5. Push ke GitHub → connect Railway

---

## Limitation (untuk dokumentasi/laporan)

Model dilatih pada dataset RIAWELC yang dipartisi pada level tile (bukan level specimen). Tiles dari radiograf yang sama dapat muncul di set training dan test sekaligus, sehingga akurasi yang dilaporkan (mendekati 100%) berpotensi inflated akibat data leakage. Untuk validasi yang lebih representatif, diperlukan pengujian dengan specimen yang sepenuhnya terpisah dari data training. Untuk deployment, model tetap dapat digunakan namun performa pada gambar dari sumber baru dapat berbeda dari akurasi test yang dilaporkan.
