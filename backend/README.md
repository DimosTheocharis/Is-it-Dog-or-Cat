# Backend

FastAPI server that receives an image and predicts if it shows a cat or a dog.

## Model

Copy `model.pt`, `config.yaml` and `normalization.yaml` from the experiment folder of the training project to `model/`.
To use a different folder, set the environment variable `MODEL_PATH` to the path of the `.pt` file.
The server doesn't start if one of the three files is missing.

## Run locally

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

The interactive documentation is at http://localhost:8000/docs.

## Endpoints

| Endpoint | Input | Output |
|---|---|---|
| `POST /predict` | form field `file`: JPEG, PNG or WEBP, up to 10 MB and 50 megapixels | `{"prediction": "Dog", "confidence": 0.97}` |
| `GET /health` | | `{"status": "ok"}` |

`/predict` returns 400 for an invalid image, 413 for one that is too large and 422 if `file` is missing.

## Deploy to Google Cloud Run

The model files must be in `model/`, because they are copied into the container.

```
gcloud run deploy dog-or-cat-backend --source . --region <region> --memory 2Gi --allow-unauthenticated
```

`--allow-unauthenticated` makes the API public.
