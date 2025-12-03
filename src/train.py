import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    if "Age" not in df.columns or "Price" not in df.columns:
        raise ValueError("CSV must contain 'Age' and 'Price' columns.")
    return df


def build_model(degree: int = 2) -> Pipeline:
    """
    Build a sklearn Pipeline that:
    - generates polynomial features
    - applies linear regression
    """
    model = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linreg", LinearRegression()),
        ]
    )
    return model


def train_and_evaluate(df: pd.DataFrame, degree: int = 2):
    X = df[["Age"]].values  # 2D (n_samples, 1)
    y = df["Price"].values  # 1D (n_samples,)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model(degree=degree)
    model.fit(X_train, y_train)

    # Predictions for test data
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Polynomial degree: {degree}")
    print(f"Test MSE       : {mse:.4f}")
    print(f"Test R^2 Score : {r2:.4f}")

    return model, X, y


def save_model(model: Pipeline, model_path: str):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


def plot_fit(model: Pipeline, X: np.ndarray, y: np.ndarray, degree: int):
    # Sort X for a nice curve
    X_sorted = np.sort(X, axis=0)
    y_pred_line = model.predict(X_sorted)

    plt.scatter(X, y, color="blue", label="Actual data")
    plt.plot(X_sorted, y_pred_line, color="red", label=f"Degree {degree} fit")
    plt.xlabel("Car Age (years)")
    plt.ylabel("Price (lakhs)")
    plt.title("Polynomial Regression: Car Price vs Age")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, "data", "car_prices.csv")
    model_path = os.path.join(BASE_DIR, "models", "car_price_poly.pkl")

    
    DEGREE = 2

    df = load_data(data_path)
    model, X, y = train_and_evaluate(df, degree=DEGREE)
    save_model(model, model_path)
    plot_fit(model, X, y, degree=DEGREE)
