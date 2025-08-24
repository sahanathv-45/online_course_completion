import joblib
import numpy as np

class Inference:
    def __init__(self,
                 model_path="models/model.pkl",
                 scaler_path="models/scaler.pkl",
                 features_path="models/features.pkl"):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_order = joblib.load(features_path)  # list[str]

        if not isinstance(self.feature_order, list) or not self.feature_order:
            raise ValueError("Invalid or empty feature_order in features.pkl")

    def predict(self, data: dict) -> int:
        # enforce exact order & type
        try:
            row = [float(data[k]) for k in self.feature_order]
        except KeyError as e:
            raise ValueError(f"Missing required feature: {e.args[0]}")

        X = np.array(row, dtype=float).reshape(1, -1)
        Xs = self.scaler.transform(X)
        yhat = self.model.predict(Xs)[0]
        return int(yhat)
