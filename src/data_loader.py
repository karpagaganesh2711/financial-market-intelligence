import yfinance as yf

from src.config import RAW_DATA_DIR, DEFAULT_TICKER, START_DATE, END_DATE


def download_stock_data(
    ticker: str = DEFAULT_TICKER,
    start_date: str = START_DATE,
    end_date: str | None = END_DATE,
):
    """
    Download historical stock market data.
    """

    print(f"Downloading data for {ticker}...")

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data received for ticker: {ticker}")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RAW_DATA_DIR / f"{ticker.replace('.', '_')}_raw.csv"
    data.to_csv(output_file)

    print(f"Data downloaded successfully.")
    print(f"Rows: {len(data)}")
    print(f"Saved to: {output_file}")

    return data