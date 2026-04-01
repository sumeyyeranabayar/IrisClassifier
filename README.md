# Dermatoloji sınıflandırma (FastAPI + PyTorch)

PyTorch ile eğitilmiş `DermotologyClassifier` modelinin `.pth` dosyası ile web arayüzünden tahmin.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Eğitilmiş modeli `models/classifier_model.pth` konumuna koyun.

## Çalıştırma

```powershell
uvicorn app.main:app --reload
```

Tarayıcı: http://127.0.0.1:8000

## API

- `GET /api/meta` — özellik ve sınıf etiketleri
- `POST /predict` — gövde: `{"features": [ /* 34 sayı */ ]}`
