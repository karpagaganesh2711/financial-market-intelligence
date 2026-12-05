from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_PATH = MODEL_DIR / "market_regime_random_forest_final.pkl"
FEATURES_PATH = MODEL_DIR / "market_regime_features_final.pkl"
DATA_PATH = DATA_DIR / "RELIANCE_NS_advanced_features.csv"


def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features


def load_data():
    df = pd.read_csv(
        DATA_PATH,
        index_col="Date",
        parse_dates=True
    )

    return df


def prepare_features(df, feature_names):
    data = df.copy()

    # Recreate the 20-day volatility feature
    data["Volatility_20D"] = (
        data["Return_1D"].rolling(20).std()
    )

    # Keep exactly the features used during training
    missing_features = [
        col for col in feature_names
        if col not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    X = data[feature_names].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.dropna()

    return X


def predict_latest():
    model, feature_names = load_model()
    df = load_data()

    X = prepare_features(
        df,
        feature_names
    )

    latest_features = X.iloc[[-1]]

    prediction = model.predict(
        latest_features
    )[0]

    probabilities = model.predict_proba(
        latest_features
    )[0]

    classes = model.classes_

    probability_map = dict(
        zip(classes, probabilities)
    )

    confidence = probability_map[prediction]

    return {
        "date": latest_features.index[-1].strftime(
            "%Y-%m-%d"
        ),
        "predicted_regime": prediction,
        "confidence": float(confidence),
        "probabilities": {
            str(k): float(v)
            for k, v in probability_map.items()
        }
    }


if __name__ == "__main__":
    result = predict_latest()

    print("\nFinancial Market Intelligence")
    print("=" * 35)
    print(f"Date:       {result['date']}")
    print(f"Regime:     {result['predicted_regime']}")
    print(
        f"Confidence: {result['confidence'] * 100:.2f}%"
    )

    print("\nRegime probabilities:")

    for regime, probability in sorted(
        result["probabilities"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(
            f"{regime:<25} "
            f"{probability * 100:.2f}%"
        )
