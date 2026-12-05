	
from src.regime_predictor import (
    load_model,
    load_data,
    prepare_features,
    predict_latest
)


def test_model_loading():
    model, features = load_model()

    assert model is not None
    assert len(features) == 40


def test_data_loading():
    df = load_data()

    assert not df.empty
    assert "Close" in df.columns


def test_feature_preparation():
    model, features = load_model()
    df = load_data()

    X = prepare_features(df, features)

    assert not X.empty
    assert list(X.columns) == features
    assert X.isna().sum().sum() == 0


def test_latest_prediction():
    result = predict_latest()

    assert "predicted_regime" in result
    assert "confidence" in result
    assert "probabilities" in result

    assert 0 <= result["confidence"] <= 1

    assert abs(
        sum(result["probabilities"].values()) - 1
    ) < 1e-6

