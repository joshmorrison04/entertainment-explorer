# data_prep.py
import pandas as pd
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


# ------------ Netflix Cleaning ------------

def clean_netflix():
    netflix_path = RAW_DIR / "netflix_titles.csv"
    df = pd.read_csv(netflix_path)

    # Drop rows without a title or country
    df = df.dropna(subset=["title", "country"])

    # Use the first listed country as the "main" country
    df["main_country"] = (
        df["country"]
        .astype(str)
        .str.split(",")
        .str[0]
        .str.strip()
    )

    # Primary genre = first listed genre
    df["primary_genre"] = (
        df["listed_in"]
        .astype(str)
        .str.split(",")
        .str[0]
        .str.strip()
    )

    # Keep a useful subset of columns
    columns = [
        "show_id",
        "type",
        "title",
        "main_country",
        "release_year",
        "rating",
        "duration",
        "primary_genre",
        "listed_in",
        "description",
    ]
    df_clean = df[columns].drop_duplicates(subset=["title", "type", "main_country"])

    out_path = PROC_DIR / "netflix_clean.csv"
    df_clean.to_csv(out_path, index=False)
    print(f"Saved cleaned Netflix data to {out_path} (rows={len(df_clean)})")


# ------------ YouTube Cleaning ------------

def load_category_mapping():
    """
    Uses US_category_id.json to build a {category_id: category_name} mapping.
    The IDs are shared across countries.
    """
    cat_path = RAW_DIR / "US_category_id.json"
    with open(cat_path, "r") as f:
        data = json.load(f)

    items = data.get("items", [])
    mapping = {}
    for item in items:
        cid = int(item["id"])
        name = item["snippet"]["title"]
        mapping[cid] = name

    return mapping


def clean_youtube():
    # Countries we care about (your actual files)
    country_codes = ["US", "GB", "FR", "MX", "JP"]
    country_name_map = {
        "US": "United States",
        "GB": "United Kingdom",
        "FR": "France",
        "MX": "Mexico",
        "JP": "Japan",
    }

    cat_map = load_category_mapping()
    frames = []

    for code in country_codes:
        csv_path = RAW_DIR / f"{code}videos.csv"
        df = pd.read_csv(csv_path, encoding="latin-1")

        df["country_code"] = code
        df["country_name"] = df["country_code"].map(country_name_map)

        # Map category_id → human-readable category name
        df["category_name"] = df["category_id"].map(lambda x: cat_map.get(int(x), "Unknown"))

        # Keep only relevant columns
        keep_cols = [
            "video_id",
            "title",
            "channel_title",
            "category_id",
            "category_name",
            "country_code",
            "country_name",
            "publish_time",
            "views",
            "likes",
            "comment_count",
        ]
        df = df[keep_cols]

        frames.append(df)

    yt = pd.concat(frames, ignore_index=True)

    # Convert numeric columns
    yt["views"] = pd.to_numeric(yt["views"], errors="coerce")
    yt["likes"] = pd.to_numeric(yt["likes"], errors="coerce")
    yt["comment_count"] = pd.to_numeric(yt["comment_count"], errors="coerce")

    # Basic cleaning
    yt = yt.dropna(subset=["views", "likes"])
    yt = yt.drop_duplicates(subset=["video_id", "country_code"])

    # Parse publish_time into datetime
    yt["publish_time"] = pd.to_datetime(yt["publish_time"], errors="coerce")

    # To keep it light, sample if it's huge
    max_rows = 50000
    if len(yt) > max_rows:
        yt = yt.sample(max_rows, random_state=42)

    out_path = PROC_DIR / "youtube_clean.csv"
    yt.to_csv(out_path, index=False)
    print(f"Saved cleaned YouTube data to {out_path} (rows={len(yt)})")


if __name__ == "__main__":
    clean_netflix()
    clean_youtube()
    print("Data prep complete.")
