import polars as pl

def build_features(loan, payment, collateral, bureau):
    pay_agg = (
        payment
        .group_by("loan_id")
        .agg([
            pl.col("principal_component").sum().alias("total_principal_paid"),
            pl.col("days_past_due").mean().alias("avg_days_past_due"),
            pl.col("days_past_due").max().alias("max_days_past_due"),
            pl.col("payment_status").eq("MISSED").sum().alias("missed_payment_count"),
        ])
    )

    loan2 = (
        loan
        .join(pay_agg, on="loan_id", how="left")
        .with_columns([
            (pl.col("original_principal") - pl.col("total_principal_paid").fill_null(0))
            .alias("current_balance")
        ])
    )

    coll_latest = (
        collateral
        .group_by("loan_id")
        .agg(pl.col("collateral_value").max().alias("collateral_value"))
    )

    loan3 = (
        loan2
        .join(coll_latest, on="loan_id", how="left")
        .with_columns([
            (pl.col("current_balance") / pl.col("collateral_value")).alias("ltv_ratio")
        ])
    )

    bureau_latest = (
        bureau
        .sort("bureau_pull_date")
        .group_by("customer_id")
        .tail(1)
        .select([
            "customer_id",
            pl.col("bureau_score").alias("bureau_score_latest"),
            pl.col("total_utilization_pct").alias("utilization_pct_latest"),
            "delinquencies_12m",
        ])
    )

    features = (
        loan3
        .join(bureau_latest, on="customer_id", how="left")
        .with_columns([
            (pl.col("delinquencies_12m") > 0).cast(pl.Int8).alias("delinquency_flag_12m"),
            pl.when(pl.col("loan_status") == "DEFAULTED").then(1).otherwise(0)
            .alias("default_target_12m"),
        ])
        .select([
            "loan_id",
            "customer_id",
            "credit_line_number",     # <-- Issue #5 fix
            "current_balance",
            "avg_days_past_due",
            "max_days_past_due",
            "missed_payment_count",
            "ltv_ratio",
            "bureau_score_latest",
            "utilization_pct_latest",
            "delinquency_flag_12m",
            "default_target_12m",
        ])
    )

    return features
