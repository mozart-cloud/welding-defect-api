import argparse
import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import MODEL_PATH, predict, preprocess


def make_sample_image() -> bytes:
    image = Image.new("RGB", (320, 240), color=(96, 112, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test inference preprocessing/predict.")
    parser.add_argument("--image", type=Path, help="Path to one image for local inference.")
    args = parser.parse_args()

    image_bytes = args.image.read_bytes() if args.image else make_sample_image()
    tensor = preprocess(image_bytes)
    print(f"preprocess ok: shape={tensor.shape}, dtype={tensor.dtype}")

    if not MODEL_PATH.exists():
        print(f"skip predict: model not found at {MODEL_PATH}")
        return

    result = predict(image_bytes)
    print(result)


if __name__ == "__main__":
    main()
