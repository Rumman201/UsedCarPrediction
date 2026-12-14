"""Dataset EDA summary and drift detection CLI.

``usedcar-report`` (EDA mode) writes a markdown summary of the training
dataset to ``reports/eda_report.md``. With ``--new`` it compares a fresh CSV
against the reference dataset using Population Stability Index (PSI) for
numeric columns and total-variation distance for categoricals, flagging
columns above the usual 0.2 drift threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_CSV, REPORTS_DIR, ensure_dirs
from .data import parse_raw

PSI_THRESHOLD = 0.2
NUMERIC_COLS = ("year", "kilometers_driven", "mileage", "engine", "power", "seats", "new_price", "price")
CATEGORICAL_COLS = ("fuel_type", "transmission", "owner_type", "location", "car_make")


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index between two numeric samples."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, buckets + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_perc = np.histogram(expected, edges)[0] / len(expected)
    a_perc = np.histogram(actual, edges)[0] / len(actual)
    e_perc = np.clip(e_perc, 1e-4, None)
    a_perc = np.clip(a_perc, 1e-4, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def tvd(expected: pd.Series, actual: pd.Series) -> float:
    """Total variation distance between two categorical distributions."""
    e = expected.astype("string").value_counts(normalize=True)
    a = actual.astype("string").value_counts(normalize=True)
    cats = e.index.union(a.index)
    return float(0.5 * (e.reindex(cats, fill_value=0) - a.reindex(cats, fill_value=0)).abs().sum())


def drift_report(reference: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_COLS:
        if col in reference.columns and col in new.columns:
            value = psi(pd.to_numeric(reference[col], errors="coerce").to_numpy(),
                        pd.to_numeric(new[col], errors="coerce").to_numpy())
            rows.append({"column": col, "type": "numeric", "drift": round(value, 4),
                         "drifted": value > PSI_THRESHOLD})
    for col in CATEGORICAL_COLS:
        if col in reference.columns and col in new.columns:
            value = tvd(reference[col], new[col])
            rows.append({"column": col, "type": "categorical", "drift": round(value, 4),
                         "drifted": value > PSI_THRESHOLD})
    return pd.DataFrame(rows).sort_values("drift", ascending=False)


def eda_markdown(df: pd.DataFrame) -> str:
    priced = df.dropna(subset=["price"]) if "price" in df.columns else df
    lines = [
        "# Used-Car Dataset — EDA Summary",
        "",
        f"- Rows (parsed): **{len(df)}** · rows with price: **{len(priced)}**",
        (
            f"- Price (Lakh): median **{priced['price'].median():.2f}**, "
            f"mean **{priced['price'].mean():.2f}**, p90 **{priced['price'].quantile(0.9):.2f}**"
        ),
        f"- Years: **{int(df['year'].min())}–{int(df['year'].max())}** · makes: **{df['car_make'].nunique()}**",
        "",
        "## Median price by fuel type",
        "",
        priced.groupby("fuel_type")["price"].median().sort_values(ascending=False).round(2).to_string(),
        "",
        "## Median price by region",
        "",
        priced.groupby("region")["price"].median().sort_values(ascending=False).round(2).to_string(),
        "",
        "## Top 10 makes by listings",
        "",
        df["car_make"].value_counts().head(10).to_string(),
        "",
        "## Missing values (top)",
        "",
        df.isna().sum().sort_values(ascending=False).head(8).to_string(),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EDA summary or drift report for used-car data.")
    parser.add_argument("--reference", default=str(RAW_CSV), help="Reference (training) CSV")
    parser.add_argument("--new", default=None, help="New CSV to check for drift (enables drift mode)")
    parser.add_argument("--out", default=None, help="Output markdown path")
    args = parser.parse_args(argv)

    ensure_dirs()
    reference = parse_raw(pd.read_csv(args.reference))

    if args.new:
        new = parse_raw(pd.read_csv(args.new))
        table = drift_report(reference, new)
        out_path = Path(args.out) if args.out else REPORTS_DIR / "drift_report.md"
        flagged = table[table["drifted"]]
        md = "\n".join([
            "# Drift Report (reference vs new)",
            "",
            f"Columns checked: **{len(table)}** · drifted (PSI/TVD > {PSI_THRESHOLD}): **{len(flagged)}**",
            "",
            table.to_string(index=False),
            "",
        ])
        out_path.write_text(md, encoding="utf-8")
        out_path.with_suffix(".json").write_text(
            json.dumps(table.to_dict(orient="records"), indent=2), encoding="utf-8"
        )
        print(md)
        print(f"Wrote {out_path}")
    else:
        out_path = Path(args.out) if args.out else REPORTS_DIR / "eda_report.md"
        md = eda_markdown(reference)
        out_path.write_text(md, encoding="utf-8")
        print(md)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
