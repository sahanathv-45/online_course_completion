import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class TrainModel:
    def __init__(self, data_path="data/dataset.csv", model_dir="models"):
        self.data_path = data_path
        self.model_dir = model_dir
        self.model = None
        self.scaler = StandardScaler()
        self.feature_order = None  # will store column order

    def load_data(self):
        df = pd.read_csv(self.data_path)
        return df

    def preprocess(self, df):
        import numpy as np

        # Separate features and target
        X = df.drop(columns=["completed_course"])
        y = df["completed_course"]

        # Store feature order (for inference consistency)
        self.feature_order = list(X.columns)

        # Encode categorical (text) columns
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

        # Replace inf/nan
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)

        # Debug
        print("NaNs before scaling:", X.isna().sum().sum())

        # Scale
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        print("NaNs after scaling:", np.isnan(X_scaled).sum())

        if np.isnan(X_scaled).any() or np.isinf(X_scaled).any():
            X_scaled = np.nan_to_num(X_scaled)

        return train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    def train(self, X_train, y_train):
        self.model = LogisticRegression(max_iter=500)
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ Model Accuracy: {acc:.2f}")

    def save_model(self):
        os.makedirs(self.model_dir, exist_ok=True)
        # Save model + scaler
        joblib.dump(self.model, os.path.join(self.model_dir, "model.pkl"))
        joblib.dump(self.scaler, os.path.join(self.model_dir, "scaler.pkl"))
        # Save feature order
        joblib.dump(self.feature_order, os.path.join(self.model_dir, "features.pkl"))
        print("✅ Model, scaler, and features.pkl saved in 'models/'")

    def run(self):
        df = self.load_data()
        X_train, X_test, y_train, y_test = self.preprocess(df)
        self.train(X_train, y_train)
        self.evaluate(X_test, y_test)
        self.save_model()

if __name__ == "__main__":
    trainer = TrainModel()
    trainer.run()
