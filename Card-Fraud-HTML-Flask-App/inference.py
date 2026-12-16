import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
RAW_FIELDS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]

class InputError(ValueError):
    """Raised when a transaction record is invalid."""

class BaselineNN(nn.Module):
    def __init__(self, in_dim, dropout=0.10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.network(x).squeeze(1)

class MainDeepNN(nn.Module):
    def __init__(self, in_dim, dropout=0.30):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.network(x).squeeze(1)

class FraudPredictor:
    def __init__(self):
        config_file = ARTIFACT_DIR / "model_config.json"
        scaler_file = ARTIFACT_DIR / "scaler.joblib"
        if not config_file.exists() or not scaler_file.exists():
            raise FileNotFoundError(
                "Required files: artifacts/model_config.json and artifacts/scaler.joblib"
            )

        self.config = json.loads(config_file.read_text(encoding="utf-8"))
        self.feature_names = self.config["input_features"]
        self.model_name = self.config["selected_model"]

        # Milestone 2 stores separate validation thresholds for both models.
        if self.model_name == "Main_Deep_Neural_Network":
            self.threshold = float(self.config["main_validation_threshold"])
            self.model = MainDeepNN(len(self.feature_names))
            weights_file = ARTIFACT_DIR / "main_deep_neural_network.pt"
        elif self.model_name == "Baseline_Neural_Network":
            self.threshold = float(self.config["baseline_validation_threshold"])
            self.model = BaselineNN(len(self.feature_names))
            weights_file = ARTIFACT_DIR / "baseline_neural_network.pt"
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")

        if not weights_file.exists():
            raise FileNotFoundError(f"Missing model weights: {weights_file.name}")

        self.scaler = joblib.load(scaler_file)
        self.device = torch.device("cpu")
        torch.set_num_threads(1)
        try:
            state = torch.load(weights_file, map_location="cpu", weights_only=True)
        except TypeError:  # compatibility with older PyTorch releases
            state = torch.load(weights_file, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def validate(self, record):
        if not isinstance(record, dict):
            raise InputError("The input must be a JSON object.")
        missing = [field for field in RAW_FIELDS if field not in record]
        if missing:
            preview = ", ".join(missing[:6])
            suffix = " ..." if len(missing) > 6 else ""
            raise InputError(f"Missing required fields: {preview}{suffix}")

        clean = {}
        for field in RAW_FIELDS:
            try:
                value = float(record[field])
            except (TypeError, ValueError):
                raise InputError(f"{field} must contain a number.")
            if not math.isfinite(value):
                raise InputError(f"{field} must be a finite number.")
            clean[field] = value

        if clean["Time"] < 0:
            raise InputError("Time must be zero or greater.")
        if clean["Amount"] < 0:
            raise InputError("Amount must be zero or greater.")
        return clean

    def make_feature_row(self, raw):
        hour = (raw["Time"] / 3600.0) % 24.0
        engineered = {f"V{i}": raw[f"V{i}"] for i in range(1, 29)}
        engineered["log_amount"] = math.log1p(raw["Amount"])
        engineered["hour_sin"] = math.sin(2 * math.pi * hour / 24.0)
        engineered["hour_cos"] = math.cos(2 * math.pi * hour / 24.0)
        return np.asarray(
            [[engineered[name] for name in self.feature_names]],
            dtype=np.float32
        )

    def predict(self, record):
        raw = self.validate(record)
        features = self.make_feature_row(raw)
        scaled = self.scaler.transform(features).astype(np.float32)
        tensor = torch.from_numpy(scaled).to(self.device)

        start = time.perf_counter()
        with torch.inference_mode():
            probability = float(torch.sigmoid(self.model(tensor)).item())
        elapsed_ms = (time.perf_counter() - start) * 1000

        is_fraud = probability >= self.threshold
        return {
            "label": "Potential fraud" if is_fraud else "Likely legitimate",
            "is_fraud": is_fraud,
            "probability": probability,
            "confidence_percent": probability * 100,
            "threshold": self.threshold,
            "latency_ms": elapsed_ms,
            "model_name": self.model_name
        }

    def predict_json(self, payload):
        if not payload or not payload.strip():
            raise InputError("Please enter transaction data. The input is empty.")
        try:
            record = json.loads(payload)
        except json.JSONDecodeError:
            raise InputError("Invalid JSON. Use the example format and try again.")
        return self.predict(record)
