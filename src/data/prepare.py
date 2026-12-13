"""Download the pinned public dataset and project a deterministic store-SKU panel."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import duckdb

REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"
SHA256 = "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d"
URL = (
    "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/"
    f"{REVISION}/data/train.parquet?download=true"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(cache):
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with TemporaryDirectory(dir=cache.parent) as directory:
            temporary = Path(directory) / cache.name
            with urlopen(URL, timeout=120) as response, temporary.open("wb") as destination:
                shutil.copyfileobj(response, destination)
            if file_sha256(temporary) != SHA256:
                raise ValueError("Downloaded dataset failed SHA-256 verification")
            temporary.replace(cache)
    if file_sha256(cache) != SHA256:
        raise ValueError(f"Cached dataset failed SHA-256 verification at {cache}")
    return cache


def prepare(cache, output):
    source = download(cache)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory, duckdb.connect() as connection:
        relation = connection.read_parquet(str(source))
        subset = relation.filter(
            "left(sha256(concat_ws(':', city_id, store_id, product_id)), 1) IN ('0', '1')"
        )
        projected = subset.project(
            "city_id, store_id, product_id, cast(dt as date) AS date, "
            "sale_amount AS observed_sales, discount AS price_fraction, "
            "stock_hour6_22_cnt AS stockout_hours, "
            "holiday_flag AS holiday, activity_flag AS activity"
        )
        temporary = Path(directory) / "part-00000.parquet"
        projected.write_parquet(str(temporary), compression="snappy")
        temporary.replace(output / temporary.name)
    print(f"Prepared panel at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/movement.parquet"))
    args = parser.parse_args()
    prepare(args.cache, args.output)


if __name__ == "__main__":
    main()
