import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from difflib import SequenceMatcher

# ---------------------------------------
# Load cleaned data
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"

@st.cache_data
def load_data():
    netflix = pd.read_csv(PROC_DIR / "netflix_clean.csv")
    youtube = pd.read_csv(PROC_DIR / "youtube_clean.csv")
    return netflix, youtube

def get_common_countries(netflix, youtube):
    nf = set(netflix["main_country"].dropna().unique())
    yt = set(youtube["country_name"].dropna().unique())
    return sorted(nf.intersection(yt))


# ---------------------------------------
# Global Trends (Horizontal Charts)
# ---------------------------------------

def show_global_trends(netflix, youtube):
    # Netflix
    st.subheader("Netflix: Top Genres Globally")

    top_genres = (
        netflix["primary_genre"]
        .value_counts()
        .head(10)
        .rename_axis("Genre")
        .reset_index(name="Count")
    )

    fig, ax = plt.subplots()
    ax.barh(top_genres["Genre"], top_genres["Count"])
    ax.set_xlabel("Count")
    ax.set_ylabel("Genre")
    ax.invert_yaxis()
    st.pyplot(fig)

    # YouTube
    st.subheader("YouTube: Top Categories by Total Views")

    yt_cat = (
        youtube.groupby("category_name")["views"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .rename_axis("Category")
        .reset_index(name="Total Views")
    )

    fig2, ax2 = plt.subplots()
    ax2.barh(yt_cat["Category"], yt_cat["Total Views"])
    ax2.set_xlabel("Total Views")
    ax2.set_ylabel("Category")
    ax2.invert_yaxis()
    st.pyplot(fig2)


# ---------------------------------------
# Country-Level Insights
# ---------------------------------------

def show_country_insights(netflix, youtube, countries):
    country = st.selectbox("Select a country", countries)

    col1, col2 = st.columns(2)

    # Netflix section
    with col1:
        st.subheader(f"Netflix in {country}")
        nf = netflix[netflix["main_country"] == country]

        if nf.empty:
            st.write("No Netflix data for this country.")
        else:
            top_nf_genres = (
                nf["primary_genre"]
                .value_counts()
                .head(5)
                .rename_axis("Genre")
                .reset_index(name="Count")
            )

            fig_nf, ax_nf = plt.subplots()
            ax_nf.barh(top_nf_genres["Genre"], top_nf_genres["Count"])
            ax_nf.set_xlabel("Count")
            ax_nf.set_ylabel("Genre")
            ax_nf.invert_yaxis()
            st.pyplot(fig_nf)

            st.write("Sample titles:")
            st.dataframe(
                nf[["title", "type", "release_year", "primary_genre", "rating"]].head(10)
            )

    # YouTube section
    with col2:
        st.subheader(f"YouTube in {country}")
        yt = youtube[youtube["country_name"] == country]

        if yt.empty:
            st.write("No YouTube data for this country.")
        else:
            top_yt = (
                yt.groupby("category_name")["views"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .rename_axis("Category")
                .reset_index(name="Total Views")
            )

            fig_yt, ax_yt = plt.subplots()
            ax_yt.barh(top_yt["Category"], top_yt["Total Views"])
            ax_yt.set_xlabel("Total Views")
            ax_yt.set_ylabel("Category")
            ax_yt.invert_yaxis()
            st.pyplot(fig_yt)

            st.write("Sample trending videos:")
            st.dataframe(
                yt[["title", "channel_title", "category_name", "views", "likes"]].head(10)
            )


# ---------------------------------------
# Country Detection (Improved)
# ---------------------------------------

def parse_country_from_query(query, countries):
    q = query.lower().strip()

    # 1. Exact match
    for c in countries:
        if c.lower() in q:
            return c

    # 2. Synonym map
    synonyms = {
        "united states": ["us", "usa", "american", "america"],
        "united kingdom": ["uk", "british", "england"],
        "france": ["french"],
        "mexico": ["mexican"],
        "japan": ["japanese"]
    }

    for country, syn_list in synonyms.items():
        for syn in syn_list:
            if syn in q:
                for c in countries:
                    if c.lower() == country:
                        return c

    # 3. Fuzzy matching
    def similarity(a, b):
        return SequenceMatcher(None, a, b).ratio()

    best_country = None
    best_score = 0

    for c in countries:
        score = similarity(q, c.lower())
        if score > best_score and score > 0.6:
            best_country = c
            best_score = score

    return best_country


# ---------------------------------------
# Platform Detection (NEW)
# ---------------------------------------

def detect_platform(query):
    q = query.lower()

    youtube_keywords = ["youtube", "video", "videos", "trending"]
    netflix_keywords = ["netflix", "show", "shows", "movie", "movies", "film", "series"]

    for w in youtube_keywords:
        if w in q:
            return "YouTube"

    for w in netflix_keywords:
        if w in q:
            return "Netflix"

    return "Netflix"  # default


# ---------------------------------------
# Netflix Popularity Score
# ---------------------------------------

def compute_netflix_popularity(df):
    years = df["release_year"]
    year_norm = (years - years.min()) / (years.max() - years.min() + 1)

    genre_counts = df["primary_genre"].value_counts()
    genre_score = df["primary_genre"].map(genre_counts)
    genre_norm = (genre_score - genre_score.min()) / (genre_score.max() - genre_score.min() + 1)

    score = (0.7 * year_norm) + (0.3 * genre_norm)
    return score


# ---------------------------------------
# Smart Netflix Recommendations
# ---------------------------------------

def recommend_netflix_smart(netflix, base_row, max_recs=10):
    country = base_row["main_country"]
    base_genre = base_row["primary_genre"]
    base_title = base_row["title"]

    subset = netflix[netflix["main_country"] == country].copy()
    subset = subset[subset["title"] != base_title]

    subset["genre_score"] = subset["listed_in"].apply(
        lambda x: 1 if base_genre in x else 0.5
    )

    years = subset["release_year"]
    subset["recency_score"] = (years - years.min()) / (years.max() - years.min() + 1)

    subset["final_score"] = (
        0.6 * subset["genre_score"] +
        0.4 * subset["recency_score"]
    )

    return subset.sort_values("final_score", ascending=False).head(max_recs)


# ---------------------------------------
# YouTube Recommendations (same)
# ---------------------------------------

def recommend_youtube(youtube, base_row, max_recs=10):
    country = base_row["country_name"]
    category = base_row["category_name"]

    candidates = youtube[
        (youtube["country_name"] == country)
        & (youtube["category_name"] == category)
        & (youtube["title"] != base_row["title"])
    ]

    return candidates.sort_values("views", ascending=False).head(max_recs)


# ---------------------------------------
# Search & Recommendations (NEW)
# ---------------------------------------

def show_search_and_recommendations(netflix, youtube, countries):
    user_query = st.text_input(
        "Search (example: Best shows in France right now)",
        value=""
    )

    if not user_query:
        return

    detected_country = parse_country_from_query(user_query, countries)
    if detected_country is None:
        st.write("Couldn't detect a country. Please choose one:")
        detected_country = st.selectbox("Country", countries)
    else:
        st.write(f"Detected country: **{detected_country}**")

    # NEW: automatic platform detection
    platform = detect_platform(user_query)
    st.write(f"Detected platform: **{platform}**")

    # ---------------------
    # NETFLIX MODE
    # ---------------------
    if platform == "Netflix":
        nf = netflix[netflix["main_country"] == detected_country]

        if nf.empty:
            st.write("No Netflix results for this country.")
            return

        nf = nf.copy()
        nf["popularity_score"] = compute_netflix_popularity(nf)
        results = nf.sort_values("popularity_score", ascending=False).head(15)

        st.write("Search results:")
        st.dataframe(
            results[["title", "type", "release_year", "primary_genre", "rating"]]
        )

        titles = results["title"].tolist()
        choice = st.selectbox("See recommendations similar to:", ["(none)"] + titles)

        if choice != "(none)":
            base_row = results[results["title"] == choice].iloc[0]
            recs = recommend_netflix_smart(netflix, base_row)
            st.write("Recommended:")
            st.dataframe(
                recs[["title", "type", "release_year", "primary_genre", "rating"]]
            )

    # ---------------------
    # YOUTUBE MODE
    # ---------------------
    else:
        yt = youtube[youtube["country_name"] == detected_country]

        if yt.empty:
            st.write("No YouTube results for this country.")
            return

        results = yt.sort_values("views", ascending=False).head(20)

        st.write("Search results:")
        st.dataframe(
            results[["title", "channel_title", "category_name", "views", "likes"]]
        )

        titles = results["title"].tolist()
        choice = st.selectbox("See recommendations similar to:", ["(none)"] + titles)

        if choice != "(none)":
            base_row = results[results["title"] == choice].iloc[0]
            recs = recommend_youtube(youtube, base_row)
            st.write("Recommended:")
            st.dataframe(
                recs[["title", "channel_title", "category_name", "views", "likes"]]
            )


# ---------------------------------------
# MAIN
# ---------------------------------------

def main():
    st.title("AI-Powered Entertainment Explorer")
    st.write(
        "A simple dashboard that compares Netflix and YouTube trends across different countries."
    )
    st.write(
        "**Supported Countries**: United States, United Kingdom, France, Japan, Mexico"
    )


    netflix, youtube = load_data()
    countries = get_common_countries(netflix, youtube)


    st.header("Global Trends")
    st.write("Breakdown of genres and categories across both platforms.")
    show_global_trends(netflix, youtube)

    st.markdown("---")

    st.header("Country-Level Insights")
    st.write("Select a country to compare Netflix and YouTube content.")
    show_country_insights(netflix, youtube, countries)

    st.markdown("---")

    st.header("Search & Recommendations")
    st.write("Example: *Best shows in France right now*")
    show_search_and_recommendations(netflix, youtube, countries)


if __name__ == "__main__":
    main()
