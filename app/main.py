from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.model import (
    CLASS_LABELS_TR,
    DEFAULT_MODEL_PATH,
    FEATURE_LABELS_TR,
    load_dermotology_model,
    predict_dermotology,
)

BASE_DIR = DEFAULT_MODEL_PATH.parent.parent

app = FastAPI(title="Dermatoloji sınıflandırma")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class FeatureVector(BaseModel):
    """Model 34 boyutlu vektör bekler (eğitim kodunuzdaki girdi ile aynı sıra)."""

    features: list[float] = Field(..., min_length=34, max_length=34)


try:
    classifier_model = load_dermotology_model()
except FileNotFoundError:
    classifier_model = None


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/api/meta")
def api_meta():
    """Arayüzün özellik ve sınıf isimlerini göstermesi için."""
    return {
        "feature_labels": FEATURE_LABELS_TR,
        "class_labels": CLASS_LABELS_TR,
        "feature_count": len(FEATURE_LABELS_TR),
    }


@app.post("/predict")
def predict(body: FeatureVector):
    if classifier_model is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "Model yüklenemedi. `models/classifier_model.pth` dosyasını ekleyip sunucuyu yeniden başlatın."
            ),
        )

    return predict_dermotology(classifier_model, body.features)
