import polars as pl
from pathlib import Path
import yaml


def load_config():
    return yaml.safe_load(open("config/config.yaml"))


def scan_sources(cfg):
    base = Path(cfg["paths"]["raw"])
    f = cfg["files"]

    return (
        pl.scan_csv(base / f["customer"]),
        pl.scan_csv(base / f["loan"]),
        pl.scan_csv(base / f["payment"]),
        pl.scan_csv(base / f["collateral"]),
        pl.scan_csv(base / f["credit_bureau"]),
        pl.scan_csv(base / f["cam"]),
    )