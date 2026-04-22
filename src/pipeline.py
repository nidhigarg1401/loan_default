from pathlib import Path
import polars as pl

from src.ingestion import load_config, scan_sources
from src.dq_checks import (
    validate_loan_status,
    validate_collateral,
    validate_payment,
    validate_loan_conditions_schema,
    validate_credit_line_number,
    attach_required_conditions,
    detect_missing_underwriting_conditions,
)
from src.utils.cam_rules import validate_cam_vs_loan
from src.utils.condition_rules import apply_condition_labels
from src.transform import dim_customer, dim_loan, fact_payment
from src.features import build_features


def run_pipeline():
    cfg = load_config()

    # -------------------------
    # Load all sources as LazyFrames
    # -------------------------
    customer_lf, loan_lf, payment_lf, collateral_lf, bureau_lf, cam_lf = scan_sources(cfg)

    # Attach per-loan underwriting rules
    loan_lf = attach_required_conditions(loan_lf, cfg["underwriting_rules"])

    # -------------------------
    # Loan conditions (Issue #2 + Issue #3 + Issue #4)
    # -------------------------
    loan_conditions_lf = pl.scan_csv(
        Path(cfg["paths"]["raw"]) / "loan_conditions.csv",
        schema_overrides={"credit_line_number": pl.String}
    )

    loan_conditions_lf = validate_loan_conditions_schema(loan_conditions_lf)
    loan_conditions_lf = validate_credit_line_number(loan_conditions_lf)
    loan_conditions_lf = apply_condition_labels(loan_conditions_lf, cfg)

    # Issue 3: Hard fail if credit line number invalid
    credit_errors = (
        loan_conditions_lf
        .filter(pl.col("is_valid_credit_line_number") == False)
        .collect()
    )
    if credit_errors.height > 0:
        print("❌ Invalid credit_line_number detected:")
        print(credit_errors)
        raise ValueError("Credit line number validation failed (Issue 3).")
    else:
        print("✔ Credit line number validation passed")

    # ---------------------------------------------------------
# Issue 5: Attach credit_line_number to loan table
# ---------------------------------------------------------
    loan_lf = loan_lf.join(
       loan_conditions_lf.select(["loan_id", "credit_line_number"]),
       on="loan_id",
       how="left"
   ) 

    # ---------------------------------------------------------
    # Issue 4: Missing Underwriting Conditions Detection
    # ---------------------------------------------------------
    missing_underwriting = detect_missing_underwriting_conditions(
        loan_conditions_lf,
        loan_lf
    )

    bad = missing_underwriting.filter(pl.col("missing_count") > 0).collect()

    if bad.height > 0:
        print("❌ Missing underwriting-required conditions (per-loan rules):")
        print(bad)
        raise ValueError("Underwriting condition propagation failed (Issue 4).")
    else:
        print("✔ All underwriting-required conditions satisfied per loan rules.")

    # -------------------------
    # Data Quality Checks
    # -------------------------
    allowed = cfg["validation"]["allowed_loan_status"]
    loan_lf = validate_loan_status(loan_lf, allowed)
    collateral_lf = validate_collateral(collateral_lf)
    payment_lf = validate_payment(payment_lf)

    # -------------------------
    # CAM validation (Issue #1)
    # -------------------------
    loan_cam_validated = validate_cam_vs_loan(loan_lf, cam_lf)

    errors_df = (
        loan_cam_validated
        .filter(pl.col("cam_validation_error").is_not_null())
        .collect()
    )

    if errors_df.height > 0:
        print("❌ CAM validation errors found:")
        print(errors_df)
        raise ValueError("CAM validation failed. Fix data before running pipeline.")
    else:
        print("✔ CAM validation passed")

    # -------------------------
    # Dimensions and Facts
    # -------------------------
    dim_cust_df = dim_customer(customer_lf).collect()
    dim_loan_df = dim_loan(loan_lf).collect()
    fact_payment_df = fact_payment(payment_lf).collect()

    # -------------------------
    # Features
    # -------------------------
    features_lf = build_features(loan_lf, payment_lf, collateral_lf, bureau_lf)
    features_df = features_lf.collect()

    # -------------------------
    # Output directories
    # -------------------------
    Path(cfg["paths"]["processed"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["output"]).mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Write outputs
    # -------------------------
    dim_cust_df.write_csv(Path(cfg["paths"]["processed"]) / "dim_customer.csv")
    dim_loan_df.write_csv(Path(cfg["paths"]["processed"]) / "dim_loan.csv")
    fact_payment_df.write_csv(Path(cfg["paths"]["processed"]) / "fact_payment.csv")
    features_df.write_parquet(
    Path(cfg["paths"]["output"]) / "fct_default_risk_features.parquet"
)


    print("Pipeline completed successfully.")


if __name__ == "__main__":
    run_pipeline()
