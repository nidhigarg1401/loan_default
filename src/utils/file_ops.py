import polars as pl
from pathlib import Path

def load_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pl.read_csv(path)

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)