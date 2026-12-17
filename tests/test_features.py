import pandas as pd
from features import add_features


def make_row(**overrides):
    row = {
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "tenure": 10,
        "MonthlyCharges": 50.0,
        "TotalCharges": 500.0,
        "PaymentMethod": "Bank transfer (automatic)",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_num_services():
    assert add_features(make_row()).loc[0, "num_services"] == 3


def test_zero_tenure_no_division_error():
    out = add_features(make_row(tenure=0, TotalCharges=0.0))
    assert out.loc[0, "avg_monthly_spend"] == 0.0


def test_autopay_flag():
    assert add_features(make_row()).loc[0, "is_autopay"] == 1
    assert add_features(make_row(PaymentMethod="Mailed check")).loc[0, "is_autopay"] == 0


def test_tenure_group():
    assert add_features(make_row(tenure=10)).loc[0, "tenure_group"] == "0-12"
    assert add_features(make_row(tenure=70)).loc[0, "tenure_group"] == "61+"