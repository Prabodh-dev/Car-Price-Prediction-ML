import os
import argparse
import joblib
import numpy as np


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first using src/train.py."
        )
    model = joblib.load(model_path)
    return model


def predict_price(model, age: float) -> float:
    X = np.array([[age]])  # 2D array shape (1, 1)
    price = model.predict(X)[0]
    return price


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict car price from age using polynomial regression model."
    )
    parser.add_argument(
        "--age",
        type=float,
        required=True,
        help="Age of the car in years (e.g., 4.5)",
    )
    args = parser.parse_args()

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "car_price_poly.pkl")

    model = load_model(model_path)
    predicted_price = predict_price(model, args.age)

    print(f"Predicted price for a {args.age}-year-old car: {predicted_price:.2f} lakhs")
