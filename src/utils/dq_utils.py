import polars as pl


def flag_invalid(df, condition, message, flag_col):
    return df.with_columns([
        pl.when(condition)
        .then(pl.lit(message))
        .otherwise(pl.lit(None))
        .alias(flag_col)
    ])