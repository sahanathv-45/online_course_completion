from fastapi import FastAPI, HTTPException
from pydantic import create_model
from app.inference import Inference

# Initialize FastAPI
app = FastAPI(title="Course Completion Prediction API", version="0.1.0")

# Initialize inference engine (loads model, scaler, and features order)
inf = Inference()

# Build a Pydantic model dynamically from the saved feature order
def create_dynamic_model(feature_order):
    # each field: required float
    fields = {col: (float, ...) for col in feature_order}
    return create_model("PredictRequest", **fields)

feature_order = inf.feature_order
PredictRequest = create_dynamic_model(feature_order)

@app.get("/")
def root():
    return {"message": "Course Completion Prediction API is running"}

# Optional helper to see the expected feature names (useful in Swagger/tests)
@app.get("/features")
def features():
    return {"features": feature_order}

@app.post("/predict")
def predict(request: PredictRequest):
    try:
        data = request.dict()          # dict with ALL required features
        prediction = inf.predict(data) # uses same order as in training
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
