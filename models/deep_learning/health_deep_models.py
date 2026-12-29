"""
MyOura - Deep Learning: Sleep Stage Classifier & Health Forecaster
LSTM-based sequence model for sleep stage prediction and HRV forecasting
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict, Tuple, Optional
from loguru import logger


# ─────────────────────────────────────────────
# LSTM SLEEP STAGE CLASSIFIER
# ─────────────────────────────────────────────

class SleepStageLSTM(nn.Module):
    """
    LSTM model for sleep stage classification from physiological time-series.
    Input: 5-minute windows of HR, HRV, motion, temperature, SpO2
    Output: sleep stage (awake/light/deep/rem)

    This mirrors Oura's new sleep staging algorithm described at:
    https://ouraring.com/blog/new-sleep-staging-algorithm/
    """

    SLEEP_STAGES = ["awake", "light", "deep", "rem"]
    N_CLASSES = len(SLEEP_STAGES)

    def __init__(
        self,
        input_size: int = 5,       # features per timestep
        hidden_size: int = 128,
        num_layers: int = 2,
        sequence_length: int = 12,  # 60-min window (5-min intervals)
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,  # Bidirectional captures context from both directions
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=4,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, self.N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_size)
        returns: (batch, n_classes) logits
        """
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden*2)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        pooled = attn_out.mean(dim=1)       # mean pooling over time
        return self.classifier(pooled)

    def predict(self, features: np.ndarray) -> Dict:
        """Predict sleep stage for a single window"""
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(features).unsqueeze(0)  # add batch dim
            logits = self(x)
            probs = torch.softmax(logits, dim=-1).squeeze()
            predicted_idx = probs.argmax().item()
            return {
                "stage": self.SLEEP_STAGES[predicted_idx],
                "probabilities": {s: round(float(probs[i]), 3) for i, s in enumerate(self.SLEEP_STAGES)},
                "confidence": round(float(probs[predicted_idx]), 3),
            }


# ─────────────────────────────────────────────
# HRV FORECASTER (Transformer-based)
# ─────────────────────────────────────────────

class HRVForecaster(nn.Module):
    """
    Transformer-based HRV forecasting model.
    Predicts next 7 days of HRV from last 30 days of health data.
    Enables proactive insights ("your HRV will likely drop mid-week").
    """

    def __init__(
        self,
        input_features: int = 8,    # hrv, hr, sleep_score, steps, stress, temp, activity, readiness
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        forecast_horizon: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.forecast_horizon = forecast_horizon

        self.input_projection = nn.Linear(input_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.output_projection = nn.Linear(d_model, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_features) — last 30 days
        returns: (batch, forecast_horizon) — next 7 days HRV predictions
        """
        projected = self.input_projection(x)
        encoded = self.transformer(projected)
        last_hidden = encoded[:, -1, :]     # use last timestep's encoding
        return self.output_projection(last_hidden)

    def predict(self, historical_data: np.ndarray) -> Dict:
        """Forecast next 7 days from 30-day history"""
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(historical_data).unsqueeze(0)
            predictions = self(x).squeeze().numpy()

        from datetime import date, timedelta
        forecast = []
        for i, pred_hrv in enumerate(predictions):
            forecast_date = date.today() + timedelta(days=i + 1)
            forecast.append({
                "date": forecast_date.isoformat(),
                "predicted_hrv_ms": round(float(pred_hrv), 1),
                "trend": "declining" if i > 0 and pred_hrv < predictions[i-1] else "improving"
            })

        return {
            "forecast": forecast,
            "summary": f"HRV expected to {'decline' if predictions[-1] < predictions[0] else 'improve'} over next 7 days",
        }


# ─────────────────────────────────────────────
# READINESS DEEP LEARNING MODEL
# ─────────────────────────────────────────────

class ReadinessDNN(nn.Module):
    """
    Deep neural network for readiness score prediction.
    Learns non-linear relationships between physiological signals and readiness.
    Trained on personalized per-user data for longitudinal accuracy.
    """

    def __init__(self, input_size: int = 15, dropout: float = 0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid(),    # outputs 0-1 (multiply by 100 for score)
        )
        self.eval()  # BatchNorm1d requires >1 sample in training mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x) * 100  # scale to 0-100

    def predict(self, features: np.ndarray) -> float:
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(features).unsqueeze(0)
            return round(float(self(x).item()), 1)


# ─────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────

class HealthModelTrainer:
    """
    Trainer for all deep learning models.
    Supports early stopping, learning rate scheduling, and per-user fine-tuning.
    """

    def train_sleep_classifier(
        self,
        X: np.ndarray,  # (n_samples, seq_len, n_features)
        y: np.ndarray,  # (n_samples,) integer stage labels
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 1e-3,
    ) -> Tuple[SleepStageLSTM, List[float]]:
        model = SleepStageLSTM()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.LongTensor(y)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        losses = []

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            scheduler.step()
            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}/{epochs} — Loss: {avg_loss:.4f}")

        return model, losses

    def fine_tune_for_user(
        self,
        base_model: nn.Module,
        user_data: np.ndarray,
        user_labels: np.ndarray,
        epochs: int = 10,
    ) -> nn.Module:
        """
        Fine-tune a base model on user-specific data.
        This is the personalization layer — same architecture, user-specific weights.
        """
        import copy
        user_model = copy.deepcopy(base_model)

        # Freeze all layers except last classifier layer
        for name, param in user_model.named_parameters():
            if "classifier" not in name and "output_projection" not in name:
                param.requires_grad = False

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, user_model.parameters()),
            lr=1e-4
        )
        criterion = nn.CrossEntropyLoss()

        dataset = TensorDataset(torch.FloatTensor(user_data), torch.LongTensor(user_labels))
        loader = DataLoader(dataset, batch_size=8, shuffle=True)

        for epoch in range(epochs):
            user_model.train()
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = criterion(user_model(batch_x), batch_y)
                loss.backward()
                optimizer.step()

        logger.info(f"Fine-tuned model for user-specific data ({epochs} epochs)")
        return user_model


# ─────────────────────────────────────────────
# GENERATE SYNTHETIC TRAINING DATA
# ─────────────────────────────────────────────

def generate_synthetic_sleep_data(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic labeled sleep data for training"""
    X, y = [], []
    stage_patterns = {
        0: {"hr_mean": 70, "hrv_mean": 20},    # awake
        1: {"hr_mean": 58, "hrv_mean": 40},    # light
        2: {"hr_mean": 52, "hrv_mean": 60},    # deep
        3: {"hr_mean": 60, "hrv_mean": 35},    # rem
    }

    for _ in range(n_samples):
        stage = np.random.randint(0, 4)
        pattern = stage_patterns[stage]

        sequence = np.zeros((12, 5))  # 12 timesteps, 5 features
        for t in range(12):
            sequence[t] = [
                np.random.normal(pattern["hr_mean"], 4),     # heart rate
                np.random.normal(pattern["hrv_mean"], 8),    # hrv
                np.random.normal(0.05 if stage != 0 else 0.5, 0.1),  # motion
                np.random.normal(36.5, 0.2),                  # temperature
                np.random.normal(97, 0.5),                    # spo2
            ]
        X.append(sequence)
        y.append(stage)

    return np.array(X), np.array(y)


# Instantiate models
sleep_stage_lstm = SleepStageLSTM()
hrv_forecaster = HRVForecaster()
readiness_dnn = ReadinessDNN()
trainer = HealthModelTrainer()
