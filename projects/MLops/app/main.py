# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import redis
import pickle
import json
import hashlib
import logging

# -------------------- CONFIG --------------------
REDIS_HOST = "127.0.0.1"
REDIS_PORT = 6379
REDIS_DB = 0
CACHE_TTL_SECONDS = 24 * 3600
MODEL_REDIS_KEY = "telco_model:xgb"

# -------------------- LOGGING --------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TelcoChurnAPI")

# -------------------- Redis Setup --------------------
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)

# -------------------- Load Model from Redis --------------------
try:
    model_data = r.get(MODEL_REDIS_KEY)
    if not model_data:
        raise ValueError(f"No model found in Redis with key {MODEL_REDIS_KEY}")
    model = pickle.loads(model_data)
    logger.info("Model loaded from Redis successfully.")
except Exception as e:
    logger.exception("Failed to load model from Redis")
    raise RuntimeError(f"Failed to load model from Redis: {e}")

# -------------------- FastAPI App --------------------
app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- Input Schema --------------------
class CustomerFeatures(BaseModel):
    tenure: int = Field(..., ge=0)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    gender: str
    partner: str
    dependents: str
    phone_service: str
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    contract_type: str
    payment_method: str
    paperless_billing: str

# -------------------- Utilities --------------------
def make_cache_key(payload: dict) -> str:
    s = json.dumps(payload, sort_keys=True)
    return "telco_pred:" + hashlib.sha256(s.encode()).hexdigest()

def preprocess_input(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    # One-hot encoding for all categorical variables
    categorical_cols = [
        'gender','partner','dependents','phone_service','multiple_lines',
        'internet_service','online_security','online_backup','device_protection',
        'tech_support','streaming_tv','streaming_movies','contract_type',
        'payment_method','paperless_billing'
    ]
    df = pd.get_dummies(df, columns=categorical_cols)

    # Add missing columns expected by model
    missing_cols = set(model.feature_names_in_) - set(df.columns)
    for col in missing_cols:
        df[col] = 0

    # Reorder columns
    df = df[model.feature_names_in_]

    return df

# -------------------- Routes --------------------
@app.get("/")
def root():
    return {"message": "Telco Churn Prediction API is running."}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/debug/model")
def debug_model():
    try:
        model_data = r.get(MODEL_REDIS_KEY)
        if not model_data:
            return {"status": "error", "message": f"No model found in Redis with key {MODEL_REDIS_KEY}"}

        loaded_model = pickle.loads(model_data)

        info = {
            "status": "ok",
            "model_type": str(type(loaded_model)),
            "feature_names_in": list(getattr(loaded_model, "feature_names_in_", [])),
        }

        # If it's a pipeline, show steps
        if hasattr(loaded_model, "steps"):
            info["pipeline_steps"] = [step[0] for step in loaded_model.steps]

        return info

    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/predict")
def predict(payload: CustomerFeatures):
    try:
        input_data = payload.dict()
        cache_key = make_cache_key(input_data)

        # Check Redis cache
        cached = r.get(cache_key)
        if cached:
            result = json.loads(cached)
            result["cached"] = True
            return result

        # Preprocess input
        df = preprocess_input(input_data)

        # Predict
        proba = float(model.predict_proba(df)[:, 1][0])
        pred = int(proba >= 0.5)

        result = {
            "churn_prediction": pred,
            "churn_probability": proba,
            "cached": False
        }

        # Cache result
        r.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(result))

        return result

    except Exception as e:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
