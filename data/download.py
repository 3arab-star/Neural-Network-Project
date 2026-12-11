"""Download the original UCI bank-full.csv without extra packages."""

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "raw" / "bank-full.csv"


def download(output: Path = DEFAULT_OUTPUT) -> None:
    if output.is_file():
        print(f"Using existing dataset at {output}")
        return

    with urlopen(DOWNLOAD_URL, timeout=60) as response:
        archive_data = response.read()
    with ZipFile(BytesIO(archive_data)) as archive:
        bank_zip = archive.read("bank.zip")
    with ZipFile(BytesIO(bank_zip)) as archive:
        dataset = archive.read("bank-full.csv")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(dataset)
    print(f"Saved dataset to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    download(args.output)
