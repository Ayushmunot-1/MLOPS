import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
import joblib
import os

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split into train-test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set experiment name
mlflow.set_experiment("iris_random_forest_experiment")

# Start MLflow run
with mlflow.start_run():

    # Parameters
    n_estimators = 100
    max_depth = 4
    random_state = 42
    epochs = 5  # simulated epochs

    # Log parameters
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("epochs", epochs)

    # Simulated epoch training
    for epoch in range(1, epochs + 1):
        # Train model incrementally (simulating progressive epochs)
        model = RandomForestClassifier(
            n_estimators=int(n_estimators * epoch / epochs),
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # Probabilities for log loss
        y_train_prob = model.predict_proba(X_train)
        y_test_prob = model.predict_proba(X_test)

        # Metrics
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        train_loss = log_loss(y_train, y_train_prob)
        test_loss = log_loss(y_test, y_test_prob)
        f1 = f1_score(y_test, y_test_pred, average="macro")

        # Log metrics for each epoch
        mlflow.log_metric("train_accuracy", train_acc, step=epoch)
        mlflow.log_metric("test_accuracy", test_acc, step=epoch)
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("test_loss", test_loss, step=epoch)
        mlflow.log_metric("f1_score", f1, step=epoch)

    # Save final model
    os.makedirs("artifacts", exist_ok=True)
    model_path = "artifacts/random_forest_model.pkl"
    joblib.dump(model, model_path)

    # Log artifact and model
    mlflow.log_artifact(model_path)
    mlflow.sklearn.log_model(model, "model")

    print(
        f"Run completed successfully!\nFinal Test Accuracy = {test_acc:.3f}, "
        f"Train Accuracy = {train_acc:.3f}, Test Loss = {test_loss:.3f}"
    )
