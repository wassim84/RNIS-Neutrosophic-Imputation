import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def is_numeric_series(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return True
    try:
        pd.to_numeric(s.dropna(), errors="raise")
        return True
    except Exception:
        return False


def build_label_mapping(values: pd.Series) -> Dict[object, int]:
    unique_vals = sorted(values.dropna().unique(), key=lambda x: str(x))
    return {v: i for i, v in enumerate(unique_vals)}


def apply_mappings(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, Dict[str, Dict[object, int]]]:
    mappings: Dict[str, Dict[object, int]] = {}
    out_df = df.copy()
    for col in columns:
        mapping = build_label_mapping(out_df[col])
        mappings[col] = mapping
        out_df[col] = out_df[col].map(mapping)
    return out_df, mappings


def detect_categorical_columns(df: pd.DataFrame) -> List[str]:
    candidates: List[str] = []
    for col in df.columns:
        if is_numeric_series(df[col]):
            continue
        candidates.append(col)
    return candidates


def handle_missing(df: pd.DataFrame, mode: str, fill_value: Optional[float]) -> Tuple[pd.DataFrame, str]:
    if mode == "drop":
        before = len(df)
        df2 = df.dropna()
        after = len(df2)
        return df2, f"Dropped rows with any missing values: {before - after} rows removed."
    if mode == "fill":
        df2 = df.fillna(fill_value)
        return df2, f"Filled missing values with {fill_value}."
    # keep
    return df, "Kept missing values as-is (they may remain NaN in numeric output)."


def generate_report(
    input_path: str,
    output_path: str,
    report_path: str,
    original_shape: Tuple[int, int],
    final_shape: Tuple[int, int],
    encoded_columns: List[str],
    mappings: Dict[str, Dict[object, int]],
    missing_note: str,
    skipped_numeric: List[str],
) -> None:
    lines: List[str] = []
    lines.append("Dataset Formatting Report")
    lines.append("=========================")
    lines.append(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(f"Input file: {os.path.abspath(input_path)}")
    lines.append(f"Output file: {os.path.abspath(output_path)}")
    lines.append("")
    lines.append(f"Shape before: {original_shape[0]} rows x {original_shape[1]} cols")
    lines.append(f"Shape after:  {final_shape[0]} rows x {final_shape[1]} cols")
    lines.append("")
    lines.append(f"Missing values handling: {missing_note}")
    lines.append("")
    if skipped_numeric:
        lines.append("Columns kept as numeric:")
        for col in skipped_numeric:
            lines.append(f"- {col}")
        lines.append("")
    if encoded_columns:
        lines.append("Encoded columns and label mappings:")
        for col in encoded_columns:
            lines.append(f"- {col}:")
            mapping = mappings.get(col, {})
            # sort by assigned code
            for value, code in sorted(mapping.items(), key=lambda kv: kv[1]):
                # stringify value safely
                try:
                    v_str = json.dumps(value)
                except TypeError:
                    v_str = str(value)
                lines.append(f"  {code} <- {v_str}")
        lines.append("")
    else:
        lines.append("No columns were encoded.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Convert selected dataset values to numeric and generate a report.")
    parser.add_argument("--input", required=True, help="Path to input CSV file.")
    parser.add_argument("--output", required=False, help="Path to output CSV file (default: add _numeric before extension).")
    parser.add_argument(
        "--columns",
        required=False,
        help="Comma-separated list of columns to encode. If omitted, non-numeric columns are auto-detected.",
    )
    parser.add_argument(
        "--missing",
        choices=["keep", "drop", "fill"],
        default="keep",
        help="How to handle missing values before encoding (default: keep).",
    )
    parser.add_argument(
        "--fill-value",
        type=float,
        default=0.0,
        help="Value to use when --missing=fill (default: 0.0)",
    )
    parser.add_argument(
        "--report",
        required=False,
        help="Path to write the text report (default: alongside output, with _modifications.txt).",
    )

    args = parser.parse_args()

    input_path = args.input
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    base, ext = os.path.splitext(input_path)
    output_path = args.output if args.output else f"{base}_numeric{ext or '.csv'}"
    report_path = args.report if args.report else f"{base}_modifications.txt"

    df = pd.read_csv(input_path)
    original_shape = df.shape

    # Determine columns to encode
    if args.columns:
        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        missing_cols = [c for c in columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in dataset: {missing_cols}")
    else:
        columns = detect_categorical_columns(df)

    skipped_numeric = [c for c in df.columns if c not in columns]

    # Missing handling
    df2, missing_note = handle_missing(df, args.missing, args.fill_value)

    # Apply mappings
    df3, mappings = apply_mappings(df2, columns)

    # Persist
    df3.to_csv(output_path, index=False)

    # Report
    generate_report(
        input_path=input_path,
        output_path=output_path,
        report_path=report_path,
        original_shape=original_shape,
        final_shape=df3.shape,
        encoded_columns=columns,
        mappings=mappings,
        missing_note=missing_note,
        skipped_numeric=skipped_numeric,
    )

    print(f"Written numeric dataset to: {output_path}")
    print(f"Written report to: {report_path}")


if __name__ == "__main__":
    main()


