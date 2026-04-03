"""
IMDb Movie Recommendation System – Streamlit App
Run: streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from recommender import MovieRecommender

st.set_page_config(
    page_title="IMDb Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-title  { font-size: 2.4rem; font-weight: 800; color: #F5C518; text-align: center; }
.sub-title   { font-size: 1.05rem; color: #aaa; text-align: center; margin-bottom: 1.5rem; }
.card        { background: #1c1c1c; border-radius: 12px; padding: 1rem 1.4rem;
               margin-bottom: 0.9rem; border-left: 4px solid #F5C518; }
.movie-name  { font-size: 1.1rem; font-weight: 700; color: #F5C518; }
.score-badge { background: #333; border-radius: 20px; padding: 2px 10px;
               font-size: 0.8rem; color: #ccc; float: right; }
.storyline   { font-size: 0.9rem; color: #ccc; margin-top: 0.4rem; }
</style>
""", unsafe_allow_html=True)

CSV_PATH = "imdb_movies_2024.csv"


@st.cache_resource(show_spinner="Loading recommendation engine ...")
def load_recommender(path):
    return MovieRecommender(path)


# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    top_n = st.slider("Number of recommendations", 1, 10, 5)
    show_eda = st.checkbox("Show dataset analytics", value=False)
    st.markdown("---")
    st.markdown("**How it works**\n\nScrapes IMDb 2024 movies, then uses **TF-IDF + Cosine Similarity** to find movies with similar storylines.")

# Header
st.markdown('<p class="main-title">🎬 IMDb Movie Recommender</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Find movies with similar storylines — powered by NLP & Cosine Similarity</p>', unsafe_allow_html=True)

# CSV check
if not os.path.exists(CSV_PATH):
    st.error(
        "❌ Dataset not found!\n\n"
        "Please run the scraper first in your terminal:\n"
        "```\npython imdb_scraper.py\n```"
    )
    st.stop()

rec = load_recommender(CSV_PATH)
df = rec.get_dataframe()

# EDA Section
if show_eda:
    st.markdown("## 📊 Dataset Analytics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Movies", len(df))
    c2.metric("Avg Storyline Words", int(df["storyline"].str.split().str.len().mean()))
    c3.metric("Unique Titles", df["movie_name"].nunique())

    tab1, tab2 = st.tabs(["Storyline Length", "Top TF-IDF Terms"])
    with tab1:
        df["word_count"] = df["storyline"].str.split().str.len()
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.histplot(df["word_count"], bins=30, color="#F5C518", ax=ax)
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Movies")
        ax.set_title("Storyline Word Count Distribution")
        st.pyplot(fig)
        plt.close()

    with tab2:
        top_terms = rec.top_tfidf_terms(20)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=top_terms, x="mean_tfidf", y="term", color="#F5C518", ax=ax)
        ax.set_xlabel("Mean TF-IDF Weight")
        ax.set_title("Top 20 Terms by TF-IDF Weight")
        st.pyplot(fig)
        plt.close()

    with st.expander("View Raw Dataset"):
        st.dataframe(df[["movie_name", "storyline"]].head(50), use_container_width=True)
    st.markdown("---")

# Recommendation Section
st.markdown("## 🔍 Get Movie Recommendations")

mode = st.radio(
    "Input mode",
    ["✏️ Enter a custom storyline", "🎥 Pick an existing movie"],
    horizontal=True,
)

user_input = ""
if mode == "✏️ Enter a custom storyline":
    user_input = st.text_area(
        "Describe your ideal movie plot:",
        placeholder="e.g. A soldier travels back in time to prevent a war that destroys humanity.",
        height=120,
    )
else:
    selected = st.selectbox("Select a movie:", sorted(df["movie_name"].unique()))
    row = df[df["movie_name"] == selected].iloc[0]
    user_input = row["storyline"]
    st.info(f"**Storyline:** {user_input}")

if st.button("🎬 Find Similar Movies", use_container_width=True, type="primary"):
    if not user_input.strip():
        st.warning("Please enter a storyline first.")
    else:
        with st.spinner("Finding matches ..."):
            try:
                results = rec.recommend(user_input, top_n=top_n)
            except ValueError as e:
                st.error(str(e))
                st.stop()

        if results.empty:
            st.warning("No recommendations found. Try a different storyline.")
        else:
            st.markdown(f"### 🏆 Top {len(results)} Recommendations")

            # Similarity chart
            fig, ax = plt.subplots(figsize=(7, 2.5))
            colors = ["#F5C518" if i == 0 else "#444" for i in range(len(results))]
            ax.barh(results["movie_name"][::-1], results["similarity_score"][::-1], color=colors[::-1])
            ax.set_xlabel("Cosine Similarity Score")
            ax.set_xlim(0, max(results["similarity_score"]) * 1.2 or 1)
            ax.set_title("Similarity Scores")
            st.pyplot(fig)
            plt.close()

            st.markdown("---")

            for rank, row in enumerate(results.itertuples(), 1):
                st.markdown(
                    f'<div class="card">'
                    f'<span class="movie-name">#{rank} &nbsp; {row.movie_name}</span>'
                    f'<span class="score-badge">Score: {row.similarity_score:.4f}</span>'
                    f'<p class="storyline">{row.storyline}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            csv_out = results.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results as CSV", csv_out, "recommendations.csv", "text/csv")

st.markdown("---")
st.markdown(
    "<center style='color:#555;font-size:0.8rem;'>Built with Selenium · NLTK · Scikit-learn · Streamlit</center>",
    unsafe_allow_html=True,
)
