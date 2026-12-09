# PlantCare AI — Full-Stack Web Application

Full-stack fruit and vegetable plant leaf disease detection platform with:

- **Frontend:** HTML + Tailwind CSS + JavaScript SPA (`templates/index.html`, `static/styles.css`, `static/app.js`)
- **Backend:** Starlette + Uvicorn REST API (`app.py`)
- **Database:** SQLite persistence (`database.py` → `data/plantcare.db`)
- **AI Models:**
  - Pre-trained **38-Class Fruit & Vegetable AI** (`onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX` via Transformers.js) covering Apple, Blueberry, Cherry (Powdery Mildew), Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash (Powdery Mildew), Strawberry, and Tomato.
  - **Custom In-Browser Trainer** (TensorFlow.js + MobileNet v2) for extra crops and Powdery Mildew samples, exportable as `plant-care.json` and persisted on the server (`/api/models/plant-care`).

## Project Structure

```text
PlantCareAI-FullStack/
├── .gitignore
├── README.md
├── requirements.txt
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

## Run Tests

```bash
pytest -v
```
