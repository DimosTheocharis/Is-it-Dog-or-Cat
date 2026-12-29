"""
API that predicts if an image shows a cat or a dog.

Example:
    MODEL_PATH="model/model.pt" uvicorn main:app --reload
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel

from test_model import load_model, predict

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pt")
MAX_FILE_SIZE = 10 * 1024 * 1024   # 10 MB
MAX_PIXELS = 50_000_000            # a small file can still need a lot of memory when it is decoded
FORMATS = ["JPEG", "PNG", "WEBP"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once, when the server starts. If a file is missing, the server doesn't start
    app.state.model = load_model(MODEL_PATH)
    yield


app = FastAPI(title="Is it Dog or Cat", lifespan=lifespan)


class Prediction(BaseModel):
    prediction: str     # "Cat" or "Dog"
    confidence: float   # 0-1



@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/health")
def health():
    return {"status": "ok"}


# Not async, so that FastAPI runs it in a thread and a prediction doesn't block the other requests
@app.post("/predict")
def predict_image(request: Request, file: UploadFile) -> Prediction:
    if file.size > MAX_FILE_SIZE:
        raise HTTPException(413, f"The file is larger than {MAX_FILE_SIZE // 1024 ** 2} MB")

    try:
        # open() reads only the header. load() decodes the pixels, so the size is checked first
        image = Image.open(file.file, formats=FORMATS)
        too_big = image.width * image.height > MAX_PIXELS
        if not too_big:
            image.load()
    except Image.DecompressionBombError:
        too_big = True
    except Exception:   # Pillow raises many different errors for damaged files
        raise HTTPException(400, f"The file is not a valid image. Accepted formats: {', '.join(FORMATS)}")
    if too_big:
        raise HTTPException(413, f"The image has more than {MAX_PIXELS // 10 ** 6} megapixels")

    prediction, confidence = predict(image, *request.app.state.model)
    return Prediction(prediction=prediction, confidence=confidence)
