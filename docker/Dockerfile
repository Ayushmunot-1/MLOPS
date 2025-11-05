# ==============================================
# Dockerfile for FastAPI + ML App
# ==============================================

# 1️⃣ Use official Python image
FROM python:3.10-slim

# 2️⃣ Set working directory
WORKDIR /app

# 3️⃣ Copy files
COPY app.py /app
COPY model.joblib /app

# 4️⃣ Install dependencies
RUN pip install fastapi uvicorn scikit-learn joblib

# 5️⃣ Expose FastAPI port
EXPOSE 8000

# 6️⃣ Run the API server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
