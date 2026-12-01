import argparse
import urllib.request
from pathlib import Path

from prepare import ROOT, SOURCE_SHA256, SOURCE_URL, file_sha256


def download(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_sha256(destination) != SOURCE_SHA256:
            raise ValueError("Existing file does not match the verified source checksum")
        print(f"Verified {destination}")
        return
    partial = destination.with_suffix(".parquet.partial")
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "LondonElectricityProject/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
        while block := response.read(8 * 1024 * 1024):
            output.write(block)
    if file_sha256(partial) != SOURCE_SHA256:
        raise ValueError("Downloaded file does not match the verified source checksum")
    partial.replace(destination)
    print(f"Downloaded and verified {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the project's UK hourly source")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/uk_60m.parquet")
    download(parser.parse_args().output)
