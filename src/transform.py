import polars as pl


def dim_customer(df):
    return df.select([
        "customer_id",
        "first_name",
        "last_name",
        "date_of_birth",
        "annual_income",
        "employment_status",
        "risk_segment",
        pl.col("state_code").alias("state"),
    ])


def dim_loan(df):
    """
    Issue #5 fix: include credit_line_number in the loan dimension output.
    """
    return df.select([
        "loan_id",
        "customer_id",
        "loan_type",
        "origination_date",
        "maturity_date",
        "original_principal",
        "interest_rate",
        "loan_status",
        "purpose_code",
        "credit_line_number",   # <-- Issue #5 fix
    ])


def fact_payment(df):
    return df
