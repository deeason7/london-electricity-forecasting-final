import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from features import HISTORY_COLUMNS, build_household_features


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "5ca4fea6015b419468397f628d590d0a62f0f641f8beee5d10223b38a18d7592"
SOURCE_URL = (
    "https://huggingface.co/datasets/OpenSynth/TUDelft-Electricity-Consumption-1.0/"
    "resolve/main/60m_resolution_uk/uk_60m.parquet"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_households(path):
    reader = pq.ParquetFile(path)
    locations = {}
    for number in range(reader.num_row_groups):
        ids = reader.read_row_group(number, columns=["id"]).column("id").unique().to_pylist()
        if None in ids:
            raise ValueError("Source contains missing household IDs")
        for household_id in ids:
            locations.setdefault(household_id, []).append(number)

    @lru_cache(maxsize=2)
    def read_group(number):
        frame = reader.read_row_group(
            number, columns=["id", "datetime", "target", "category"]
        ).to_pandas(ignore_metadata=True).rename(columns={
            "id": "household_id", "datetime": "timestamp", "target": "target_kwh"
        })
        if not frame.category.eq("60m").all():
            raise ValueError("Source contains a resolution other than 60m")
        return {key: group for key, group in frame.groupby("household_id", sort=False)}

    # Some households reappear much later in the source file.
    for household_id in sorted(locations):
        pieces = [read_group(number)[household_id] for number in locations[household_id]]
        yield pd.concat(pieces, ignore_index=True)


def clean_household(frame):
    data = frame.loc[:, ["household_id", "timestamp", "target_kwh"]].copy()
    values = data.target_kwh.to_numpy(dtype=float)
    finite = np.isfinite(values)
    on_hour = data.timestamp.notna() & data.timestamp.eq(data.timestamp.dt.floor("h"))
    audit = {
        "household_id": str(data.household_id.iloc[0]),
        "source_rows": len(data),
        "finite_readings": int(finite.sum()),
        "missing_timestamps": int(data.timestamp.isna().sum()),
        "off_hour_timestamps": int((data.timestamp.notna() & ~on_hour).sum()),
        "nonfinite_readings": int((~finite).sum()),
        "negative_readings": int((finite & (values < 0)).sum()),
    }
    data = data.loc[on_hour & finite & (values >= 0)].sort_values("timestamp")
    audit["invalid_rows_removed"] = audit["source_rows"] - len(data)
    duplicate = data.timestamp.duplicated(keep=False)
    conflicts = data.loc[duplicate].groupby("timestamp").target_kwh.nunique()
    conflict_times = conflicts.index[conflicts > 1]
    audit["conflicting_duplicate_hours"] = len(conflict_times)
    audit["conflicting_rows_removed"] = int(data.timestamp.isin(conflict_times).sum())
    data = data.loc[~data.timestamp.isin(conflict_times)]
    audit["identical_duplicates_removed"] = int(data.timestamp.duplicated().sum())
    data = data.drop_duplicates("timestamp").reset_index(drop=True)
    audit["clean_rows"] = len(data)
    if data.empty:
        audit.update(first_hour=None, last_hour=None, expected_hours=0,
                     missing_internal_hours=0, gap_runs=0, longest_gap_hours=0,
                     zero_readings=0)
        return data, audit
    differences = data.timestamp.diff().dt.total_seconds().div(3600).fillna(1)
    missing = differences.sub(1).clip(lower=0)
    audit.update(
        first_hour=str(data.timestamp.iloc[0]), last_hour=str(data.timestamp.iloc[-1]),
        expected_hours=int(len(data) + missing.sum()),
        missing_internal_hours=int(missing.sum()),
        gap_runs=int((missing > 0).sum()), longest_gap_hours=int(missing.max()),
        zero_readings=int(data.target_kwh.eq(0).sum()),
    )
    return data, audit


def prepare(source, output, overwrite=False):
    checksum = file_sha256(source)
    if checksum != SOURCE_SHA256:
        raise ValueError("Source checksum differs from the project's verified UK file")
    parquet = pq.ParquetFile(source)
    stats = [parquet.metadata.row_group(i).column(0).statistics
             for i in range(parquet.num_row_groups)]
    first, last = pd.Timestamp(min(s.min for s in stats)), pd.Timestamp(max(s.max for s in stats))
    total_hours = int((last - first) / pd.Timedelta(hours=1)) + 1
    eda_end = first + pd.Timedelta(hours=int(total_hours * 0.85))

    feature_dir = output / "data/processed/features"
    tables = output / "reports/tables"
    sample_dir = output / "data/sample"
    for folder in (feature_dir, tables, sample_dir):
        folder.mkdir(parents=True, exist_ok=True)
    existing = list(feature_dir.glob("part-*.parquet"))
    if existing and not overwrite:
        raise FileExistsError("Features exist; use --overwrite to rebuild generated files")
    (output / "data/manifest.json").unlink(missing_ok=True)
    (tables / "verification.json").unlink(missing_ok=True)
    for path in existing:
        path.unlink()

    rng = np.random.default_rng(4347)
    histogram_edges = np.concatenate([np.arange(0, 5.0001, 0.05), [np.inf]])
    histogram = np.zeros(len(histogram_edges) - 1, dtype=np.int64)
    hour_sum, hour_count = np.zeros(24), np.zeros(24, dtype=np.int64)
    weekday_sum, weekday_count = np.zeros(7), np.zeros(7, dtype=np.int64)
    month_sum, month_count = np.zeros(12), np.zeros(12, dtype=np.int64)
    audits, random_samples, smoke_samples, examples = [], [], [], []
    dev_rows, dev_sum, dev_square_sum, dev_zeros, dev_high = 0, 0., 0., 0, 0
    source_min, source_max = np.inf, -np.inf
    writer = None
    sample_households = []
    try:
        for index, household in enumerate(iter_households(source)):
            clean, audit = clean_household(household)
            if clean.empty:
                audit["history_complete_rows"] = 0
                audits.append(audit)
                continue
            features = build_household_features(clean)
            audit["history_complete_rows"] = int(features.history_complete.sum())
            audits.append(audit)
            source_min = min(source_min, float(clean.target_kwh.min()))
            source_max = max(source_max, float(clean.target_kwh.max()))
            if writer is None or index % 128 == 0:
                if writer is not None:
                    writer.close()
                shard = feature_dir / f"part-{index // 128:03d}.parquet"
                table = pa.Table.from_pandas(features, preserve_index=False)
                writer = pq.ParquetWriter(shard, table.schema, compression="zstd")
            writer.write_table(pa.Table.from_pandas(features, preserve_index=False))

            development = features.loc[features.timestamp < eda_end]
            values = development.target_kwh.to_numpy()
            dev_rows += len(values)
            dev_sum += values.sum()
            dev_square_sum += np.square(values).sum()
            dev_zeros += int((values == 0).sum())
            dev_high += int((values > 5).sum())
            histogram += np.histogram(values, bins=histogram_edges)[0]
            for column, sums, counts, offset in (
                ("hour", hour_sum, hour_count, 0),
                ("weekday", weekday_sum, weekday_count, 0),
                ("month", month_sum, month_count, 1),
            ):
                labels = development[column].to_numpy(dtype=int) - offset
                sums += np.bincount(labels, weights=values, minlength=len(sums))
                counts += np.bincount(labels, minlength=len(counts))
            chosen = rng.random(len(development)) < 0.005
            random_samples.append(development.loc[chosen, ["target_kwh"] + HISTORY_COLUMNS])
            january = features.loc[features.timestamp.between(
                "2013-01-01", "2013-01-31 23:00:00"
            )]
            if len(sample_households) < 10 and len(january) >= 700:
                smoke_samples.append(january)
                sample_households.append(audit["household_id"])
                if len(examples) < 3:
                    examples.append(january.loc[january.timestamp < "2013-01-08",
                                                ["household_id", "timestamp", "target_kwh"]])
            if (index + 1) % 250 == 0:
                print(f"Prepared {index + 1:,} households", flush=True)
    finally:
        if writer is not None:
            writer.close()

    coverage = pd.DataFrame(audits)
    coverage.to_csv(tables / "household_coverage.csv", index=False)
    sampled = pd.concat(random_samples, ignore_index=True)
    sampled.corr().to_csv(tables / "feature_correlations.csv", index_label="feature")
    sampled.notna().astype(int).T.dot(sampled.notna().astype(int)).to_csv(
        tables / "correlation_pair_counts.csv", index_label="feature"
    )
    quantiles = sampled.target_kwh.quantile([0, .01, .25, .5, .75, .95, .99, 1])
    quantiles.rename_axis("quantile").rename("sample_kwh").to_csv(tables / "consumption_quantiles.csv")
    pd.concat(smoke_samples, ignore_index=True).to_parquet(sample_dir / "features.parquet", index=False)
    pd.concat(examples, ignore_index=True).to_csv(tables / "example_households.csv", index=False)
    pd.DataFrame({"lower_kwh": histogram_edges[:-1], "upper_kwh": histogram_edges[1:],
                  "count": histogram}).to_csv(tables / "consumption_histogram.csv", index=False)
    for name, labels, sums, counts in (
        ("hour", np.arange(24), hour_sum, hour_count),
        ("weekday", np.arange(7), weekday_sum, weekday_count),
        ("month", np.arange(1, 13), month_sum, month_count),
    ):
        means = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)
        pd.DataFrame({name: labels, "count": counts, "mean_kwh": means}).to_csv(
            tables / f"consumption_by_{name}.csv", index=False
        )

    sum_columns = ["source_rows", "finite_readings", "missing_timestamps", "off_hour_timestamps",
                   "nonfinite_readings", "negative_readings", "invalid_rows_removed",
                   "conflicting_duplicate_hours", "conflicting_rows_removed",
                   "identical_duplicates_removed", "clean_rows", "expected_hours",
                   "missing_internal_hours", "gap_runs", "zero_readings", "history_complete_rows"]
    summary = {column: int(coverage[column].sum()) for column in sum_columns}
    summary.update(
        households=len(coverage), first_hour=str(first), last_hour=str(last),
        target_min_kwh=source_min, target_max_kwh=source_max,
        households_with_gaps=int(coverage.missing_internal_hours.gt(0).sum()),
        longest_gap_hours=int(coverage.longest_gap_hours.max()),
        rows_without_complete_history=int((coverage.clean_rows - coverage.history_complete_rows).sum()),
        eda_end_exclusive=str(eda_end), development_rows=dev_rows,
        development_mean_kwh=float(dev_sum / dev_rows),
        development_std_kwh=float(np.sqrt(dev_square_sum / dev_rows - (dev_sum / dev_rows) ** 2)),
        development_zero_readings=dev_zeros, development_readings_above_5kwh=dev_high,
        correlation_sample_rows=len(sampled), correlation_sampling_probability=0.005,
        random_seed=4347, smoke_sample_households=sample_households,
        smoke_sample_rows=sum(map(len, smoke_samples)),
        feature_files=len(list(feature_dir.glob("part-*.parquet"))),
        feature_bytes=sum(p.stat().st_size for p in feature_dir.glob("part-*.parquet")),
    )
    (tables / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest = {"source_url": SOURCE_URL, "source_sha256": checksum,
                "source_bytes": source.stat().st_size, "source_rows": parquet.metadata.num_rows,
                "source_columns": parquet.schema_arrow.names,
                "timestamp_type": str(parquet.schema_arrow.field("datetime").type),
                "timestamp_policy": "Preserve source clock labels; do not assign a timezone or floor timestamps.",
                "feature_files": [p.name for p in sorted(feature_dir.glob("part-*.parquet"))],
                "feature_rows": summary["clean_rows"],
                "history_complete_rows": summary["history_complete_rows"],
                "feature_columns": features.columns.tolist(),
                "sample_purpose": "Interface checks: first 10 qualifying IDs, January 2013. Not a modeling sample."}
    (output / "data/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit the UK source and prepare household features")
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/uk_60m.parquet")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.output, args.overwrite)
