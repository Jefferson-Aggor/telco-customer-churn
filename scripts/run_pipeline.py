from pathlib import Path
import sys
import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data

from src.utils.validate_data import validate_raw_data

from src.model.train import train_model

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

# load_data -> validate_raw_data -> preprocess_data -> (validate_preprocessed_data) -> train ->
RAW_DATA = str(ROOT_DIR/'data'/'raw'/'telco-customer-churn.csv')
print(RAW_DATA)

def main():
    df_raw = load_data(RAW_DATA)

    validate_raw_data(df_raw)
    print('Validation passed')

    # Preprocessing Data
    data_preprocessed = preprocess_data(df_raw)
    print(data_preprocessed.columns)

    # Train
    model, metrics, columns, threshold = train_model(data_preprocessed)
    print(columns)

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(
            {
                "model": model,
                "columns": list(columns),
                "threshold": threshold,
            },
            ARTIFACTS / "model.pkl",
        )


if __name__ == "__main__":
    main()
