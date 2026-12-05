import pandas as pd


REQUIRED_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


def clean_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize stock market data.
    """

    df = data.copy()

    # Flatten yfinance MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Remove completely empty rows
    df = df.dropna(how="all")

    # Remove duplicate dates
    df = df[~df.index.duplicated(keep="first")]

    # Sort by date
    df = df.sort_index()

    # Standardize column names
    df.columns = [str(column).strip() for column in df.columns]

    # Check required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert market columns to numeric
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove rows without essential values
    df = df.dropna(
        subset=["Open", "High", "Low", "Close", "Volume"]
    )

    return df


def validate_stock_data(data: pd.DataFrame) -> dict:
    """
    Perform data-quality validation.
    """

    validation = {}

    validation["rows"] = len(data)
    validation["columns"] = len(data.columns)

    validation["missing_values"] = int(
        data.isnull().sum().sum()
    )

    validation["duplicate_dates"] = int(
        data.index.duplicated().sum()
    )

    validation["negative_volume"] = int(
        (data["Volume"] < 0).sum()
    )

    validation["invalid_price_relationships"] = int(
        (
            (data["High"] < data["Low"])
            | (data["High"] < data["Open"])
            | (data["High"] < data["Close"])
            | (data["Low"] > data["Open"])
            | (data["Low"] > data["Close"])
        ).sum()
    )

    validation["start_date"] = data.index.min()
    validation["end_date"] = data.index.max()

    validation["status"] = (
        "PASS"
        if (
            validation["missing_values"] == 0
            and validation["duplicate_dates"] == 0
            and validation["negative_volume"] == 0
            and validation["invalid_price_relationships"] == 0
        )
        else "CHECK"
    )

    return validation