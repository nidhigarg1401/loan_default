import pandas as pd

def highlight_errors(row, flag_col):
    if row[flag_col] is not None:
        return ["background-color: #ffcccc"] * len(row)
    return [""] * len(row)

def styled(df, flag_col):
    return df.to_pandas().style.apply(
        lambda row: highlight_errors(row, flag_col),
        axis=1
    )