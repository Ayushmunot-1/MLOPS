# ==============================================
# FastAPI + Docker – Ready to Run Code
# ==============================================

from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib

app = FastAPI(title="Iris ML API", version="1.0")

# 1️⃣ Define input schema for API
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# 2️⃣ Train and save model (only if not already saved)
try:
    model = joblib.load("model.joblib")
    print("✅ Loaded existing model.")
except:
    print("🔧 Training new model...")
    iris = load_iris()
    X, y = iris.data, iris.target
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    joblib.dump(model, "model.joblib")
    print("✅ Model trained and saved successfully.")

# 3️⃣ Define prediction endpoint
@app.post("/predict")
def predict(data: IrisInput):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]
    prediction = model.predict(features)[0]
    classes = ['setosa', 'versicolor', 'virginica']
    result = classes[prediction]
    return {"prediction": result}

# 4️⃣ Root endpoint
@app.get("/")
def home():
    return {"message": "Welcome to the Iris ML API!"}
