# Welding Defect Classifier API

FastAPI service for ONNX inference of welding radiography defect classes.

## Project Structure

```text
app/
  inference.py
  main.py
model/
  welding_model.onnx
static/
  index.html
Dockerfile
requirements.txt
```

Place the trained model at `model/welding_model.onnx` before running or deploying.

## Local Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` for the upload UI or `http://localhost:8000/docs` for Swagger.
