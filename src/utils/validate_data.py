import great_expectations as gx

CATEGORICAL_VALUES = {
    "gender":           ["Male", "Female", "Both"],
    "SeniorCitizen":    [0, 1],
    "Partner":          ["Yes", "No"],
    "Dependents":       ["Yes", "No"],
    "PhoneService":     ["Yes", "No"],
    "PaperlessBilling": ["Yes", "No"],
    "Churn":            ["Yes", "No"],
    "MultipleLines":    ["Yes", "No", "No phone service"],
    "InternetService":  ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":   ["Yes", "No", "No internet service"],
    "OnlineBackup":     ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport":      ["Yes", "No", "No internet service"],
    "StreamingTV":      ["Yes", "No", "No internet service"],
    "StreamingMovies":  ["Yes", "No", "No internet service"],
    "Contract":         ["Month-to-month", "One year", "Two year"],
    "PaymentMethod":    ["Electronic check", "Mailed check",
                         "Bank transfer (automatic)", "Credit card (automatic)"],
}

NUMERIC_RANGES = {
    "tenure":         (0, 72),
    "MonthlyCharges": (18, 120),
}


def validate_raw_data(df):
    E = gx.expectations
    context = gx.get_context()
    ds = context.data_sources.add_pandas('pandas')
    asset = ds.add_dataframe_asset(name='telco')
    batch = asset.add_batch_definition_whole_dataframe('batch')

    suite = context.suites.add(gx.ExpectationSuite(name="telco_raw"))

    for col, values in CATEGORICAL_VALUES.items():
        suite.add_expectation(E.ExpectColumnValuesToBeInSet(column=col, value_set=values))

    for col, (lo, hi) in NUMERIC_RANGES.items():
        suite.add_expectation(E.ExpectColumnValuesToBeBetween(column=col, min_value=lo, max_value=hi))

    suite.add_expectation(E.ExpectColumnValuesToBeUnique(column="customerID"))

    vd = context.validation_definitions.add(
        gx.ValidationDefinition(data=batch, suite=suite, name="telco_val")
    )

    result = vd.run(batch_parameters={"dataframe": df})

    if not result.success:
        failed = [r.expectation_config.kwargs.get("column", "table")
                  for r in result.results if not r.success]
        raise ValueError(f"Validation failed: {failed}")

    return result



