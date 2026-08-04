import pandas as pd

def preprocess_data(df: pd.DataFrame, target_col: str = 'Churn') -> pd.DataFrame:
    df.columns = df.columns.str.strip()

    if target_col not in df.columns:
        raise KeyError(f'{target_col} column not in dataframe') 

    # Drop Customer ID column
    id_cols = [c for c in df.columns if c.lower() in {"customerid", "id"}]

    if not id_cols:
        raise KeyError("ID column not found")

    df = df.drop(columns=id_cols)

     # TotalCharges often has blanks in this dataset -> coerce to float
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').astype(float)


    # Fill numeric values with 0
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0.0)


    # Get categorical data
    obj_cols = df.select_dtypes(include='object').columns


    binary_cols = [col for col in obj_cols if df[col].nunique() == 2]

    multi_cols = [col for col in obj_cols if df[col].nunique() > 2]

    # Binary Encoding
    for binary_col in binary_cols:
        if set(df[binary_col]) == {'Yes', 'No'}:
            df[binary_col] = df[binary_col].map({
                'No': 0,
                'Yes': 1
            })

        elif set(df[binary_col]) == {'Male', 'Female'}:
            df[binary_col] = df[binary_col].map({
                'Female': 0,
                'Male': 1
            })

    # One-Hot Encoding
    df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

    bool_cols = df.select_dtypes(include=bool).columns

    df[bool_cols] = df[bool_cols].astype(int)


    # Removing redundancy
    df['No_internet_service'] = (
    df['OnlineSecurity_No internet service'] |
    df['OnlineBackup_No internet service'] |
    df['DeviceProtection_No internet service'] |
    df['TechSupport_No internet service'] |
    df['StreamingTV_No internet service'] |
    df['StreamingMovies_No internet service']
).astype(int)

    drop_cols = [col for col in df.columns if 'No internet service' in col]

    df = df.drop(columns=drop_cols)

    if 'MultipleLines_No phone service' in df.columns:
        df['No_phone_service'] = df['MultipleLines_No phone service'].astype(int)

        df = df.drop(columns = ['MultipleLines_No phone service'])

    return df