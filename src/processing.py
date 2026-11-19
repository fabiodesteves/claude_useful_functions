import pandas as pd


def normalize_column_names(df: pd.DataFrame) -> None:
    """Return a copy of df with snake_case column names.

    Example: "  Order ID " -> "order_id", "Total-Amount (USD)" -> "total_amount_usd"
    """

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
