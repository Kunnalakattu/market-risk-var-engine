from pathlib import Path
import sys

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_loader import download_prices 


def main():
    print("Downloading price data…")
    df = download_prices()
    print("Downloaded price data:")
    print(df.head())
    print(f"\nRows: {len(df)}")


if __name__ == "__main__":
    main()

