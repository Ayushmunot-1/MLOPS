# wandb_tracking.py
import wandb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
import joblib
import os
import numpy as np

# Initialize W&B project
wandb.init(project="iris_experiment_tracking", name="random_forest_run")

#Define hyperparameters
config = {
    "n_estimators": 100,
    "max_depth": 4,
    "random_state": 42,
    "epochs": 5
}
wandb.config.update(config)

#Load dataset
iris = load_iris()
X, y = iris.data, iris.target

#Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=config["random_state"]
)

#Simulated epoch-based training (for logging purposes)
for epoch in range(1, config["epochs"] + 1):
    # Train model with partial number of trees to simulate progress
    model = RandomForestClassifier(
        n_estimators=int(config["n_estimators"] * epoch / config["epochs"]),
        max_depth=config["max_depth"],
        random_state=config["random_state"]
    )
    model.fit(X_train, y_train)

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Probabilities (for loss calculation)
    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)

    # Metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    train_loss = log_loss(y_train, y_train_prob)
    test_loss = log_loss(y_test, y_test_prob)
    f1 = f1_score(y_test, y_test_pred, average="macro")

    # Log epoch metrics
    wandb.log({
        "epoch": epoch,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "f1_score": f1
    })

#Final evaluation
final_model = model
os.makedirs("artifacts", exist_ok=True)
model_path = "artifacts/random_forest_model.pkl"
joblib.dump(final_model, model_path)

#Save model as W&B artifact
artifact = wandb.Artifact("random_forest_model", type="model")
artifact.add_file(model_path)
wandb.log_artifact(artifact)

#Finish run
wandb.finish()

print("Run logged successfully!")
