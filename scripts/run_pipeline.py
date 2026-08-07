from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data

from src.utils.validate_data import validate_raw_data

from src.model.train import train_model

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
    train_model(data_preprocessed)



if __name__ == "__main__":
    main()


# THIS IS INCOMPLETE. WILL CONTINUE AND OPTIMIZE IT LATER