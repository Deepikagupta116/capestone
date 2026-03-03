from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import joblib
import numpy as np
import os

app = FastAPI()

# CORS (for frontend connection)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change later in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Define Model
# -----------------------------
class LinearRegressionModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x):
        return self.linear(x)

# -----------------------------
# Load Scaler & Model
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

input_size = scaler.mean_.shape[0]
model = LinearRegressionModel(input_size)

model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "manufacturing_linear_regression.pth"),
               map_location=torch.device("cpu"))
)

model.eval()

# -----------------------------
# Input Schema
# -----------------------------
class MachineInput(BaseModel):
    features: list

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def home():
    return {"message": "Manufacturing ML API is running 🚀"}

@app.post("/predict")
def predict(data: MachineInput):

    if len(data.features) != input_size:
        return {"error": f"Expected {input_size} features"}

    input_array = np.array([data.features])
    input_scaled = scaler.transform(input_array)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    with torch.no_grad():
        prediction = model(input_tensor)

    prediction_value = max(0, float(prediction.item()))

    return {"Predicted_Parts_Per_Hour": prediction_value}


# -----------------------------
# Run Server (Render compatible)
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)