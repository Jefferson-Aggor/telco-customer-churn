
import pandas as pd

BINARY_MAPS = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

MULTI_CATEGORIES = {
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

SERVICE_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def build_features(payload: dict, columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([payload])

    for column, mapping in BINARY_MAPS.items():
        df[column] = df[column].map(mapping)

    for column, categories in MULTI_CATEGORIES.items():
        df[column] = pd.Categorical(df[column], categories=categories)

    df = pd.get_dummies(df, columns=list(MULTI_CATEGORIES), drop_first=True)

    for column in df.select_dtypes(include=bool).columns:
        df[column] = df[column].astype(int)

    df["No_internet_service"] = int(
        any(payload[c] == "No internet service" for c in SERVICE_COLUMNS)
    )
    df["No_phone_service"] = int(payload["MultipleLines"] == "No phone service")
    df = df.drop(columns=[c for c in df.columns if "No internet service" in c])
    df = df.drop(columns=["MultipleLines_No phone service"], errors="ignore")

    return df.reindex(columns=columns, fill_value=0)