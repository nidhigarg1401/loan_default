import polars as pl

def apply_condition_labels(df: pl.LazyFrame, cfg: dict) -> pl.LazyFrame:
    """
    Replace condition codes with dynamic labels from config.yaml.
    Works entirely in LazyFrame mode.
    """
    mapping = cfg.get("conditions", {})

    # Convert dict → LazyFrame
    map_lf = pl.LazyFrame({
        "condition_code": list(mapping.keys()),
        "condition_label": list(mapping.values())
    })

    return (
        df
        .join(map_lf, on="condition_code", how="left")
        .with_columns([
            pl.col("condition_label").fill_null("UNKNOWN CONDITION")
        ])
    )
