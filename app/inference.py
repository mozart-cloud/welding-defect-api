import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


MODEL_PATH = Path(__file__).parent.parent / "model" / "welding_model.onnx"
INPUT_NAME = "image"
OUTPUT_NAME = "logits"
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_LABELS = ["Crack", "Porosity", "Lack of Penetration", "No Defect"]
CLASS_CODES = ["CR", "PO", "LP", "ND"]

_session = None


def get_session() -> ort.InferenceSession:
    """Load the ONNX model once and reuse it across requests."""
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Place welding_model.onnx inside the model directory."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        _session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    return _session


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Convert image bytes to a float32 tensor with shape (1, 3, 224, 224)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    arr = (arr - MEAN[:, None, None]) / STD[:, None, None]
    arr = np.expand_dims(arr, axis=0)
    return arr.astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def predict(image_bytes: bytes) -> dict:
    """Predict the welding defect class from image bytes."""
    tensor = preprocess(image_bytes)
    session = get_session()

    logits = session.run([OUTPUT_NAME], {INPUT_NAME: tensor})[0][0]
    probs = softmax(logits)

    top_idx = int(np.argmax(probs))
    return {
        "prediction": CLASS_LABELS[top_idx],
        "code": CLASS_CODES[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {
            CLASS_LABELS[i]: float(probs[i]) for i in range(len(CLASS_LABELS))
        },
    }
