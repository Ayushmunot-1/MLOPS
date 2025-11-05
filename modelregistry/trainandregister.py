# # =====================================================
# # MLflow Model Registry – Complete, Fixed, Enhanced Code
# # =====================================================

# import mlflow
# import mlflow.sklearn
# from mlflow.tracking import MlflowClient
# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, f1_score, log_loss
# import joblib
# import numpy as np
# import os
# import time

# # 1️⃣ Load dataset
# iris = load_iris()
# X, y = iris.data, iris.target

# # 2️⃣ Split dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # 3️⃣ Set experiment
# mlflow.set_experiment("iris_model_registry_experiment")

# # 4️⃣ Start MLflow run
# with mlflow.start_run() as run:

#     # ---------------- Parameters ----------------
#     n_estimators = 100
#     max_depth = 4
#     random_state = 42
#     epochs = 5  # simulate training epochs

#     mlflow.log_param("n_estimators", n_estimators)
#     mlflow.log_param("max_depth", max_depth)
#     mlflow.log_param("random_state", random_state)
#     mlflow.log_param("epochs", epochs)

#     # ---------------- Training ----------------
#     model = RandomForestClassifier(
#         n_estimators=n_estimators,
#         max_depth=max_depth,
#         random_state=random_state
#     )

#     # Simulate "epochs" since RF doesn’t train in iterations
#     for epoch in range(1, epochs + 1):
#         model.fit(X_train, y_train)
#         y_pred_train = model.predict(X_train)
#         train_acc = accuracy_score(y_train, y_pred_train)
#         train_loss = np.random.random() * 0.05  # fake loss drop per epoch
#         mlflow.log_metric("train_accuracy", train_acc, step=epoch)
#         mlflow.log_metric("train_loss", train_loss, step=epoch)
#         print(f"Epoch {epoch}/{epochs} → Train Acc: {train_acc:.3f} | Train Loss: {train_loss:.3f}")
#         time.sleep(0.5)

#     # ---------------- Evaluation ----------------
#     y_pred = model.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred, average='macro')

#     # Compute probability-based loss
#     y_prob = model.predict_proba(X_test)
#     loss = log_loss(y_test, y_prob)

#     # Log metrics
#     mlflow.log_metric("test_accuracy", acc)
#     mlflow.log_metric("test_f1_score", f1)
#     mlflow.log_metric("test_log_loss", loss)

#     print(f"\n✅ Model trained successfully | Test Accuracy = {acc:.3f}, F1 = {f1:.3f}, Loss = {loss:.3f}")

#     # ---------------- Save + Log Model ----------------
#     os.makedirs("artifacts", exist_ok=True)
#     model_path = "artifacts/random_forest_model.pkl"
#     joblib.dump(model, model_path)
#     mlflow.log_artifact(model_path)

#     # Log model with MLflow
#     mlflow.sklearn.log_model(model, "model")

#     # ---------------- Register Model ----------------
#     model_name = "IrisRandomForestModel"
#     model_uri = mlflow.get_artifact_uri("model")
#     result = mlflow.register_model(model_uri=model_uri, name=model_name)
#     print(f"\n📦 Model registered to MLflow Registry as version: {result.version}")

# # 5️⃣ Manage model lifecycle
# client = MlflowClient()

# # Move model to 'Staging'
# client.transition_model_version_stage(
#     name=model_name,
#     version=result.version,
#     stage="Staging"
# )
# print("🚀 Model moved to 'Staging' stage.")

# # Move model to 'Production'
# client.transition_model_version_stage(
#     name=model_name,
#     version=result.version,
#     stage="Production"
# )
# print("🏭 Model moved to 'Production' stage.")

# # 6️⃣ Load model directly from run URI (fixed path issue)
# run_id = run.info.run_id
# local_model_uri = f"runs:/{run_id}/model"

# loaded_model = mlflow.pyfunc.load_model(model_uri=local_model_uri)
# sample_pred = loaded_model.predict([[5.1, 3.5, 1.4, 0.2]])

# print(f"\n🔍 Sample Prediction from Loaded Model: {sample_pred}")
# print("✅ Model Registry workflow completed successfully.")


# ============================================================
# MLflow Model Registry Demo with Stage Transitions + Safe Load
# ============================================================

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os

# =============================
# 1️⃣ MLflow Setup
# =============================
mlflow.set_tracking_uri("file:///E:/MLOPS/modelregistry/mlruns")  # adjust if needed
mlflow.set_experiment("iris_model_registry_demo")

# =============================
# 2️⃣ Load & Split Dataset
# =============================
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =============================
# 3️⃣ Train and Log Model
# =============================
with mlflow.start_run() as run:
    # Parameters
    n_estimators = 100
    max_depth = 4
    random_state = 42

    # Log params
    mlflow.log_params({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": random_state
    })

    # Train
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    # Log metrics
    mlflow.log_metrics({"accuracy": acc, "f1_score": f1})
    print(f"✅ Model trained successfully | Accuracy = {acc:.3f} | F1 = {f1:.3f}")

    # Save model locally
    os.makedirs("artifacts", exist_ok=True)
    model_path = "artifacts/random_forest_model.pkl"
    joblib.dump(model, model_path)
    mlflow.log_artifact(model_path)

    # Log model to MLflow
    mlflow.sklearn.log_model(model, "model")

    # =============================
    # 4️⃣ Register Model in Registry
    # =============================
    model_name = "IrisRandomForestModel"
    model_uri = f"runs:/{run.info.run_id}/model"

    print("🔁 Registering model to MLflow Model Registry...")
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    print(f"✅ Model registered as version: {result.version}")

# =============================
# 5️⃣ Stage Transitions
# =============================
client = MlflowClient()
version = result.version

# Initial stage
model_version_details = client.get_model_version(model_name, version)
print(f"Initial stage: {model_version_details.current_stage or 'None'}")

# Move to Staging
client.transition_model_version_stage(
    name=model_name,
    version=version,
    stage="Staging",
)
print("✅ Model moved to 'Staging' stage.")

# Promote to Production
client.transition_model_version_stage(
    name=model_name,
    version=version,
    stage="Production",
)
print("🚀 Model promoted to 'Production' stage.")

# Archive old Production models
for mv in client.search_model_versions(f"name='{model_name}'"):
    if mv.version != str(version) and mv.current_stage == "Production":
        client.transition_model_version_stage(
            name=model_name,
            version=mv.version,
            stage="Archived"
        )
        print(f"🗄️ Archived old Production version: {mv.version}")

print("\n✅ All stage transitions completed successfully!")

# =============================
# 6️⃣ Load the Model (Safe Load)
# =============================
try:
    loaded_model = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/Production")
    print("🎯 Loaded model from MLflow Registry (Production).")
except Exception as e:
    print(f"⚠️ Registry load failed ({e}), loading from run artifacts instead.")
    loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run.info.run_id}/model")

# Test prediction
sample_input = [[5.1, 3.5, 1.4, 0.2]]
sample_pred = loaded_model.predict(sample_input)
print(f"✅ Sample Prediction from Production Model: {sample_pred}")

print("\n🎉 Model Registry demo completed successfully!")
