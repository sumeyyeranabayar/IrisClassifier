"""Dermatoloji sınıflandırıcı: etiketler, yükleme ve çıkarım."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from app.DermotologyClassifier import DermotologyClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "classifier_model.pth"

FEATURE_COUNT = 34

# UCI Dermatology ile uyumlu öznitelik ve sınıf etiketleri (sıra eğitimle aynı olmalı).
FEATURE_LABELS_TR = [
    "Eritem",
    "Pullanma",
    "Belirgin sınırlar",
    "Kaşıntı",
    "Köbner fenomeni",
    "Poligonal papüller",
    "Foliküler papüller",
    "Oral mukoza tutulumu",
    "Diz ve dirsek tutulumu",
    "Saçlı deri tutulumu",
    "Aile öyküsü (0/1)",
    "Yaş",
    "Melanin inkontinansı",
    "İnfiltrede eozinofiller",
    "PNL infiltratı",
    "Papiller dermiste fibrozis",
    "Ekzositoz",
    "Akantoz",
    "Hiperkeratoz",
    "Parakeratoz",
    "Rete çıkıntılarında çomaklaşma",
    "Rete çıkıntılarında uzama",
    "Suprapapiller epidermiste incelme",
    "Süngerimsi püstül",
    "Mikro abseler",
    "Fokal hipergranüloz",
    "Granüler tabakanın kaybı",
    "Bazal tabakada vakuolizasyon",
    "Süngeroz",
    "Rete testere dişi görünümü",
    "Foliküler boynuz tıkacı",
    "Perifoliküler parakeratoz",
    "İnflamatuar mononükleer infiltrat",
    "Bant şeklinde infiltrat",
]

CLASS_LABELS_TR = [
    "Sedef hastalığı (psoriasis)",
    "Seboreik dermatit",
    "Liken planus",
    "Pitiriazis roze",
    "Kronik dermatit",
    "Pitiriazis rubra pilaris",
]


def load_dermotology_model(model_path: Optional[Path] = None) -> DermotologyClassifier:
    path = model_path if model_path is not None else DEFAULT_MODEL_PATH
    model = DermotologyClassifier()
    if not path.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {path}. "
            "Eğitilmiş .pth dosyanızı `models/classifier_model.pth` konumuna kopyalayın."
        )
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_dermotology(model: DermotologyClassifier, features: list[float]) -> Dict[str, Any]:
    x = torch.tensor([features], dtype=torch.float32)
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())

    names = CLASS_LABELS_TR
    return {
        "predicted_class": names[pred_idx],
        "class_index": pred_idx,
        "probabilities": {names[i]: float(probs[i].item()) for i in range(len(names))},
    }
