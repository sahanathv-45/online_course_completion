# Online Course Completion Prediction

This project predicts whether a student will complete an online course.

## 🚀 Project Structure
- `app/` → FastAPI application (inference & API endpoints)
- `scripts/` → training scripts
- `models/` → trained models (ignored in git)
- `data/` → datasets (ignored in git)
- `requirements.txt` → dependencies
- `pyproject.toml` → poetry config

## 🔧 How to Run
```bash
poetry install
uvicorn app.main:app --reload
