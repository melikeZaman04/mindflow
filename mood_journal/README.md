# mood_journal

Small prototype for a Turkish diary-style NLP pipeline that produces a 5-class
psychological risk signal from short free-text entries. This repository is a
toy prototype for a TÜBİTAK 2209-B project.

Important: This system is NOT diagnostic. It only produces heuristic "risk
signals" and should not be used for clinical decision-making.

Target classes (labels):
- `DEPRESSION` (0) — Depresyon Belirtileri
- `ANXIETY` (1) — Anksiyete / Kaygı
- `STRESS` (2) — Stres / Tükenmişlik
- `BIPOLAR` (3) — Bipolar Eğilim
- `NORMAL` (4) — Normal / İyi Oluş

Setup
-----

1. (Optional) Create and activate a virtual environment:

Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Running demos
-------------

- To run the embedding demo (computes BERTurk embeddings for sample sentences):
```powershell
python -m nlp.nlp_experiments
```

- To train and evaluate the toy classifier (small logistic regression on
  mean-pooled embeddings):
```powershell
python -m nlp.classifier_experiments
```

Notes
-----
- The dataset in `nlp/sample_data.py` is a tiny toy dataset for prototyping.
  Metrics obtained from this data are not representative of real-world
  performance. Collect annotated data and use proper evaluation if you want
  realistic results.
- The model `dbmdz/bert-base-turkish-cased` is downloaded when you run the
  demos and requires internet access.

- By default trained models are saved to `models/toy_classifier/` at the
  repository root. You can pass a custom path to the `save_model`/`load_model`
  helpers in `nlp/classifier_experiments.py` if you prefer a different location.

Running the API
---------------

After installing dependencies (see above), run the FastAPI server with uvicorn:

```powershell
uvicorn backend.app.main:app --reload
```

The interactive API docs will be available at `http://127.0.0.1:8000/docs`.

Notes:
- The server startup will attempt to initialize the SQLite DB (`journal.db`) in
  the project root and will call `load_model()` to load the saved classifier.
- Do not run uvicorn from inside the module; use the command shown above.
