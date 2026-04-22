import polars as pl
from src.utils.dq_utils import flag_invalid


def validate_cam_vs_loan(loan_df, cam_df):
    joined = loan_df.join(cam_df, on="loan_id", how="left")

    return flag_invalid(
        joined,
        condition=(
            (pl.col("loan_type") == "SHORT_TERM_RENEWAL") &
            (
                pl.col("cam_type").is_null() |
                (pl.col("cam_type") != "SHORT_TERM_CAM")
            )
        ),
        message="CAM type invalid for short-term renewal",
        flag_col="cam_validation_error",
    )