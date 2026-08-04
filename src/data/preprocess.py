import pandas as pd

def preprocess_data(df: pd.DataFrame, target_col: str = 'Churn') -> pd.DataFrame:
    if target_col not in df.columns:
        raise KeyError(f'{target_col} column not in dataframe') 

    # Drop Customer ID
    customerIDs = ['customerId', 'CustomerID', 'CustomerId']

    for id in customerIDs:
        if id not in df.columns:
            raise KeyError('ID column not found')

        df = df.drop(columns=[id], axis=1)

     # TotalCharges often has blanks in this dataset -> coerce to float
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')


    # Fill numeric values with 0
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0.0)

    return df