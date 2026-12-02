import gzip
import re
from pathlib import Path

import pandas as pd


_SNAP_KEYS = {
    "review/userId": "UserId",
    "review/profileName": "ProfileName",
    "review/score": "Score",
    "review/time": "Time",
    "review/summary": "ReviewSummary",
    "review/text": "ReviewText",
}


def _snap_records(path):
    record = {}
    active_field = None
    row_id = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as source:
        for raw_line in source:
            line = raw_line.rstrip("\r\n")
            if line.startswith("product/productId: "):
                if record:
                    row_id += 1
                    record["Id"] = row_id
                    yield record
                record = {"ProductId": line.split(": ", 1)[1]}
                active_field = None
                continue

            if line.startswith("review/helpfulness: "):
                value = line.split(": ", 1)[1]
                numerator, denominator = value.split("/", 1)
                record["HelpfulnessNumerator"] = numerator
                record["HelpfulnessDenominator"] = denominator
                active_field = None
                continue

            matched = re.match(r"^(review/[^:]+):\s?(.*)$", line)
            if matched and matched.group(1) in _SNAP_KEYS:
                source_key, value = matched.groups()
                field = _SNAP_KEYS[source_key]
                record[field] = value
                active_field = field if field == "ReviewText" else None
                continue

            if not line:
                active_field = None
            elif active_field == "ReviewText":
                record["ReviewText"] += "\n" + line

        if record:
            row_id += 1
            record["Id"] = row_id
            yield record


def load_reviews(path):
    path = Path(path)
    if path.suffix.lower() == ".gz":
        return pd.DataFrame.from_records(_snap_records(path))
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError("Use the Kaggle Reviews.csv file or the SNAP .txt.gz file.")


def clean_reviews(frame):
    if {
        "ReviewText",
        "Score",
        "ReviewDate",
        "HelpfulnessRatio",
        "ReviewLength",
    }.issubset(frame.columns):
        return frame
    data = frame.copy()
    rename = {
        "Summary": "ReviewSummary",
        "Text": "ReviewText",
        "review/summary": "ReviewSummary",
        "review/text": "ReviewText",
        "product/productId": "ProductId",
        "review/userId": "UserId",
        "review/profileName": "ProfileName",
        "review/helpfulnessNumerator": "HelpfulnessNumerator",
        "review/helpfulnessDenominator": "HelpfulnessDenominator",
        "review/score": "Score",
        "review/time": "Time",
    }
    data = data.rename(columns=rename)
    for column in [
        "ProductId",
        "UserId",
        "ProfileName",
        "ReviewSummary",
        "ReviewText",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
        "Score",
        "Time",
    ]:
        if column not in data:
            data[column] = pd.NA

    data["ReviewText"] = data["ReviewText"].fillna("").astype(str)
    data["ReviewSummary"] = data["ReviewSummary"].fillna("").astype(str)
    data["Score"] = pd.to_numeric(data["Score"], errors="coerce")
    data = data.dropna(subset=["Score"])
    data = data[data["Score"].between(1, 5) & data["ReviewText"].str.strip().ne("")]
    data["Score"] = data["Score"].astype(int)
    data = data.drop_duplicates().reset_index(drop=True)

    data["HelpfulnessNumerator"] = pd.to_numeric(
        data["HelpfulnessNumerator"], errors="coerce"
    )
    data["HelpfulnessDenominator"] = pd.to_numeric(
        data["HelpfulnessDenominator"], errors="coerce"
    )
    denominator = data["HelpfulnessDenominator"].where(
        data["HelpfulnessDenominator"] > 0
    )
    data["HelpfulnessRatio"] = data["HelpfulnessNumerator"] / denominator
    time_value = pd.to_numeric(data["Time"], errors="coerce")
    if time_value.notna().mean() > 0.8:
        data["ReviewDate"] = pd.to_datetime(time_value, unit="s", errors="coerce")
    else:
        data["ReviewDate"] = pd.to_datetime(data["Time"], errors="coerce")
    data["ReviewLength"] = data["ReviewText"].str.split().str.len()
    return data
