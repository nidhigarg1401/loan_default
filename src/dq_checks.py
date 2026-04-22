import polars as pl

# ---------------------------------------------------------
# Issue 1: Loan Status Validation
# ---------------------------------------------------------
def validate_loan_status(df: pl.LazyFrame, allowed: list) -> pl.LazyFrame:
    return df.filter(pl.col("loan_status").is_in(allowed))


# ---------------------------------------------------------
# Collateral Validation
# ---------------------------------------------------------
def validate_collateral(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.filter(pl.col("collateral_value") >= 0)


# ---------------------------------------------------------
# Payment Validation
# ---------------------------------------------------------
def validate_payment(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.filter(pl.col("days_past_due") >= 0)


# ---------------------------------------------------------
# Issue 2: Schema Validation for loan_conditions.csv
# ---------------------------------------------------------
def validate_loan_conditions_schema(df: pl.LazyFrame) -> pl.LazyFrame:
    """
    Ensure loan_conditions.csv has required columns and correct types.
    """
    required = {
        "loan_id": pl.String,
        "condition_code": pl.String,
        "credit_line_number": pl.String,
    }

    schema = df.collect_schema()

    missing = [col for col in required if col not in schema]
    if missing:
        raise ValueError(f"Missing required columns in loan_conditions.csv: {missing}")

    wrong_types = [
        col for col, dtype in required.items()
        if schema[col] != dtype
    ]
    if wrong_types:
        raise ValueError(f"Incorrect types in loan_conditions.csv: {wrong_types}")

    return df


# ---------------------------------------------------------
# Issue 3: Validate 13-digit Credit Line Number
# ---------------------------------------------------------
def validate_credit_line_number(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.with_columns([
        pl.when(
            pl.col("credit_line_number").is_null()
            | (
                (pl.col("credit_line_number").str.len_chars() == 13)
                & pl.col("credit_line_number").str.contains(r"^\d{13}$")
            )
        )
        .then(pl.lit(True))
        .otherwise(pl.lit(False))
        .alias("is_valid_credit_line_number")
    ])



# ---------------------------------------------------------
# Issue 4: Attach per-loan underwriting rules
# ---------------------------------------------------------
def attach_required_conditions(loan_df: pl.LazyFrame, rules: dict) -> pl.LazyFrame:
    rules_lf = pl.DataFrame({
        "loan_type": list(rules.keys()),
        "required_conditions": [rules[k]["required_conditions"] for k in rules]
    }).lazy()

    return loan_df.join(rules_lf, on="loan_type", how="left")


# ---------------------------------------------------------
# Issue 4: Detect missing underwriting conditions (per-loan rules)
# ---------------------------------------------------------
def detect_missing_underwriting_conditions(
    loan_conditions_df: pl.LazyFrame,
    loan_df_with_rules: pl.LazyFrame
) -> pl.LazyFrame:

    present = (
        loan_conditions_df
        .group_by("loan_id")
        .agg(pl.col("condition_code").unique().alias("present_conditions"))
    )

    combined = loan_df_with_rules.join(present, on="loan_id", how="left")

    return combined.with_columns([
        pl.col("present_conditions").fill_null([]),
        pl.col("required_conditions")
          .list.set_difference(pl.col("present_conditions"))
          .alias("missing_underwriting_conditions"),
        pl.col("required_conditions")
          .list.set_difference(pl.col("present_conditions"))
          .list.len()
          .alias("missing_count")
    ])
