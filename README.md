# PlantCare AI — Full-Stack Web Application

Full-stack fruit and vegetable plant leaf disease detection platform built to deploy as **one unified project** (no separate backend or ML model hosting required):

- **Frontend:** HTML + Tailwind CSS + JavaScript SPA (`templates/index.html`, `static/styles.css`, `static/app.js`)
- **Backend:** Starlette + Uvicorn REST API (`app.py`, wrapped for Vercel serverless via `api/index.py`)
- **Database:** SQLite persistence (`database.py` → `data/plantcare.db` locally, or `/tmp/plantcare.db` on Vercel)
- **AI Models (Browser-Side):**
  - Pre-trained **38-Class Fruit & Vegetable AI** (`onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX` via Transformers.js, `dtype: "fp32"`) covering Apple, Blueberry, Cherry (Powdery Mildew), Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash (Powdery Mildew), Strawberry, and Tomato.
  - **Custom In-Browser Trainer** (TensorFlow.js + MobileNet v2) for extra crops and Powdery Mildew samples, exportable as `plant-care.json` and persisted via `/api/models/plant-care`.

## How Hosting Works (All-in-One)

You do **not** need to deploy the backend or AI models separately:

1. **Backend & Frontend Together (`api/index.py` + `app.py` + `vercel.json`):** Vercel deploys `api/index.py` as a Python Serverless Function and rewrites `/`, `/static/*`, and `/api/*` through Starlette.
2. **AI Models Run in the Browser:** Both the 38-class ONNX classifier and custom TensorFlow.js trainer load their public model weights in the visitor's browser and run inference locally on the client device—no GPU/ML server or API keys required.
3. **Storage Caveat on Vercel:** Locally, SQLite (`data/plantcare.db`) and custom models (`models/plant-care.json`) persist permanently on disk. On Vercel serverless functions, `/tmp` is used (`PLANTCARE_DB=/tmp/plantcare.db`), which resets across serverless cold starts—use **Download `plant-care.json`** in `#/train` to keep a permanent backup of custom trained models, or connect a hosted database (e.g., Postgres/Turso) for permanent cloud history.

## Project Structure

```text
PlantCareAI-FullStack/
├── .gitignore
├── README.md
├── requirements.txt
├── vercel.json            # Vercel rewrites & Python function bundling
├── api/
│   └── index.py           # Vercel Serverless Function entrypoint
├── app.py                 # Starlette ASGI server & REST API
├── database.py            # SQLite schema & CRUD operations
├── diseases_data.py       # 28 disease profiles & 38 PlantVillage label mappings
├── templates/
│   └── index.html         # Main application shell
├── static/
│   ├── styles.css         # Custom styles
│   └── app.js             # Frontend router, AI pipelines & API client
└── tests/
    └── test_api.py        # Pytest API & database test suite
```

## Setup & Run Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Deploy to Vercel (All-in-One)

1. Connect the GitHub repo in Vercel with **Production Branch** set to `main`.
2. In **Settings → Build and Deployment**:
   - **Framework Preset:** `Other`
   - **Root Directory:** `./`
   - **Build Command / Output Directory / Install Command:** leave overrides **OFF**
3. In **Settings → Environment Variables** *(optional, auto-detected if omitted)*:
   - `PLANTCARE_DB` = `/tmp/plantcare.db` *(no secret API keys are required)*
4. In **Deployments**, click **Create Deployment** from branch `main` (do not redeploy an older commit).

## Run Tests

```bash
pytest -v
```
