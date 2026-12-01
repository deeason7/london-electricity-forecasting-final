import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    summary = json.loads((ROOT / "reports/tables/dataset_summary.json").read_text())
    folder = ROOT / "data/processed/features"
    assert sorted(p.name for p in folder.glob("part-*.parquet")) == manifest["feature_files"]
    counts = [pq.ParquetFile(folder / name).metadata.num_rows for name in manifest["feature_files"]]
    assert sum(counts) == summary["clean_rows"] == manifest["feature_rows"]
    assert (summary["clean_rows"] + summary["invalid_rows_removed"]
            + summary["identical_duplicates_removed"] + summary["conflicting_rows_removed"]
            == summary["source_rows"])

    dataset = ds.dataset(folder, format="parquet")
    eligible = dataset.count_rows(filter=ds.field("history_complete") == True)
    assert eligible == summary["history_complete_rows"]
    sample = pd.read_parquet(ROOT / "data/sample/features.parquet")
    assert not sample.duplicated(["household_id", "timestamp"]).any()
    assert set(sample.household_id) == set(summary["smoke_sample_households"])
    source = ds.dataset(ROOT / "data/raw/uk_60m.parquet", format="parquet")
    checked = 0
    groups = list(sample.groupby("household_id"))
    for household_id in ("uk_MAC000901", "uk_MAC005392"):
        group = dataset.to_table(filter=ds.field("household_id") == household_id).to_pandas()
        groups.append((household_id, group))
    for household_id, group in groups:
        raw = source.to_table(columns=["datetime", "target"],
                              filter=ds.field("id") == household_id).to_pandas()
        valid = (raw.datetime.notna() & raw.datetime.eq(raw.datetime.dt.floor("h"))
                 & np.isfinite(raw.target) & raw.target.ge(0))
        raw = raw.loc[valid]
        grouped = raw.groupby("datetime").target
        lookup = grouped.first().loc[grouped.nunique().eq(1)]
        if household_id in ("uk_MAC000901", "uk_MAC005392"):
            assert len(group) == len(lookup)
        assert not group.timestamp.duplicated().any()
        for row in group.sample(n=min(20, len(group)), random_state=4347).itertuples():
            assert row.target_kwh == lookup.loc[row.timestamp]
            for offset in (1, 24, 168):
                expected = lookup.get(row.timestamp - pd.Timedelta(hours=offset), np.nan)
                np.testing.assert_allclose(getattr(row, f"lag_{offset}h"), expected, equal_nan=True)
            hours = pd.date_range(row.timestamp - pd.Timedelta(hours=24), periods=24, freq="h")
            prior = lookup.reindex(hours)
            expected_mean = prior.mean() if prior.notna().all() else np.nan
            np.testing.assert_allclose(row.rolling_mean_24h, expected_mean, equal_nan=True)
            checked += 1
    result = {"feature_rows": sum(counts), "eligible_rows": eligible,
              "feature_files": len(counts), "sample_rows": len(sample),
              "source_checked_sample_rows": checked,
              "source_checked_households": len(groups), "status": "passed"}
    (ROOT / "reports/tables/verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
