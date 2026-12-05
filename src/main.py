from src.data_loader import download_stock_data
from src.data_cleaner import (
    clean_stock_data,
    validate_stock_data,
)
from src.config import PROCESSED_DATA_DIR


def main():

    # -------------------------------------------------
    # 1. Download raw market data
    # -------------------------------------------------

    raw_data = download_stock_data()

    print("\nRaw data preview:")
    print(raw_data.head())

    # -------------------------------------------------
    # 2. Clean the dataset
    # -------------------------------------------------

    cleaned_data = clean_stock_data(raw_data)

    print("\nCleaned data preview:")
    print(cleaned_data.head())

    print("\nDataset shape:")
    print(cleaned_data.shape)

    # -------------------------------------------------
    # 3. Validate the dataset
    # -------------------------------------------------

    validation = validate_stock_data(cleaned_data)

    print("\n========== DATA VALIDATION ==========")

    for key, value in validation.items():
        print(f"{key}: {value}")

    # -------------------------------------------------
    # 4. Save processed dataset
    # -------------------------------------------------

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        PROCESSED_DATA_DIR /
        "RELIANCE_NS_processed.csv"
    )

    cleaned_data.to_csv(output_file)

    print("\nProcessed dataset saved to:")
    print(output_file)


if __name__ == "__main__":
    main()