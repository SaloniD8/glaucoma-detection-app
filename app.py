from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
from pathlib import Path

# Import model AFTER setting env variables in model.py
from model import load_model, predict

app = FastAPI(title="DocSight Glaucoma API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files if they exist
static_path = Path("static")
if static_path.exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model at startup
print("=" * 55)
print("  DocSight — Loading Glaucoma model...")
print("=" * 55)
MODEL = load_model("best_glaucoma_model.pth")
print("✅ Model ready!\n")


def read_html(filename: str) -> str:
    """Read HTML file from templates folder."""
    paths_to_try = [
        os.path.join("templates", filename),
        filename,
    ]
    
    for path in paths_to_try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
    
    return f"<html><body>Error: {filename} not found</body></html>"


@app.get("/", response_class=HTMLResponse)
def home():
    return read_html("index.html")


@app.get("/info", response_class=HTMLResponse)
def info_page():
    return read_html("info.html")


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    try:
        import numpy as np
        import cv2  # Import ONLY when needed for prediction
        
        img_bytes = await file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse({"error": "Could not read image."}, status_code=400)
        
        result = predict(MODEL, img)
        return JSONResponse(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/health")
def health():
    return {"status": "ok", "model": "glaucoma-dual-efficientnet", "auc": 0.9731}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)