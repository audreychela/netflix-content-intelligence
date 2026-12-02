import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path


# Load saved recommendation components
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

df = joblib.load(MODELS_DIR / "netflix_data.pkl")
genre_matrix = joblib.load(MODELS_DIR / "genre_matrix.pkl")
description_matrix = joblib.load(MODELS_DIR / "description_matrix.pkl")

#adding the recommendation part
def recommend_titles(title, num_recommendations=10):

    # Find the selected title
    matching_titles = df[
        df["title"].str.lower() == title.lower()
    ]

    if matching_titles.empty:
        return pd.DataFrame()

    # Get the row position of the selected title
    idx = matching_titles.index[0]
    position = df.index.get_loc(idx)

    # Calculate genre similarity
    genre_scores = cosine_similarity(
        genre_matrix[position].reshape(1, -1),
        genre_matrix
    ).flatten()

    # Calculate description similarity
    description_scores = cosine_similarity(
        description_matrix[position],
        description_matrix
    ).flatten()

    # Combine similarities using the selected 10:90 weighting
    combined_scores = (
        0.1 * genre_scores +
        0.9 * description_scores
    )

    # Sort titles by similarity
    sorted_indices = combined_scores.argsort()[::-1]

    # Exclude the selected title
    similar_indices = [
        i for i in sorted_indices if i != position
    ][:num_recommendations]

    # Create recommendations
    recommendations = df.iloc[similar_indices][
        ["title", "listed_in", "description"]
    ].copy()

    recommendations["similarity_score"] = [
        round(combined_scores[i], 3)
        for i in similar_indices
    ]

    return recommendations.reset_index(drop=True)

# adding the streamlit interface

# STREAMLIT APPLICATION INTERFACE

st.set_page_config(
    page_title="Netflix Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CUSTOM DESIGN
st.markdown("""
<style>

.stApp {
    background: #101010;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    color: #E50914;
    font-size: 19px;
    font-weight: 900;
    letter-spacing: 5px;
    margin-bottom: 35px;
}

.hero {
    background:
        radial-gradient(ellipse at 85% 40%, rgba(229,9,20,0.35), transparent 45%),
        linear-gradient(110deg, #080808 15%, #241012 65%, #090909 100%);
    padding: 65px 55px;
    border-radius: 14px;
    border: 1px solid #292020;
    margin-bottom: 35px;
}

.hero-label {
    color: #E50914;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 4px;
    margin-bottom: 18px;
}

.hero h1 {
    color: white;
    font-size: 53px;
    line-height: 1.12;
    font-weight: 900;
    margin-bottom: 15px;
}

.hero p {
    color: #c4c4c4;
    font-size: 17px;
    max-width: 580px;
    line-height: 1.7;
}

.hero-note {
    color: #aaaaaa;
    font-size: 12px;
    margin-top: 25px;
    letter-spacing: 1px;
}

.section-heading {
    font-size: 25px;
    font-weight: 800;
    color: white;
    margin-top: 20px;
    margin-bottom: 8px;
}

.section-description {
    color: #999999;
    font-size: 14px;
    margin-bottom: 20px;
}

.recommendation-card {
    background: #5b1018 !important;
    border: 3px solid #ffffff !important;
    border-radius: 14px;
    padding: 26px;
    min-height: 270px;
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.25);
}

.recommendation-card:hover {
    transform: translateY(-5px);
    border-color: #ffffff;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.4);
}

.card-number {
    color: #E50914;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 2px;
}

.card-title {
    color: #ffffff;
    font-size: 21px;
    font-weight: 800;
    margin-top: 12px;
    margin-bottom: 12px;
}

.card-genre {
    color: #E50914;
    font-size: 12px;
    font-weight: bold;
    margin-bottom: 12px;
}

.card-description {
    color: #bdbdbd;
    font-size: 13px;
    line-height: 1.6;
}

.score {
    color: #ffffff;
    font-size: 12px;
    font-weight: bold;
    margin-top: 15px;
    border-top: 1px solid #383838;
    padding-top: 12px;
}

.stButton > button {
    background: #E50914;
    color: white;
    border: none;
    border-radius: 6px;
    height: 48px;
    font-weight: 800;
    letter-spacing: 1px;
    width: 100%;
}

.stButton > button:hover {
    background: #b20710;
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background-color: #222222;
    border: 1px solid #555555;
    color: white;
}

label {
    color: #eeeeee !important;
    font-weight: 600 !important;
}

hr {
    border-color: #333333;
}

.footer {
    text-align: center;
    color: #777777;
    font-size: 12px;
    padding: 35px 0 10px 0;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)

# LOAD CINEMATIC HERO BACKGROUND

hero_image_path = BASE_DIR / "assets" / "hero_background.png"

with open(hero_image_path, "rb") as image_file:
    hero_background = base64.b64encode(
        image_file.read()
    ).decode()

st.markdown(f"""
<style>
.hero {{
    background-image:
        linear-gradient(
            90deg,
            rgba(0, 0, 0, 0.95),
            rgba(0, 0, 0, 0.35)
        ),
        url("data:image/png;base64,{hero_background}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    min-height: 350px;
}}
</style>
""", unsafe_allow_html=True)


# BRAND HEADING
# TOP NAVIGATION BAR

st.markdown("""
<style>
.top-navigation {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 15px 5px 25px 5px;
    border-bottom: 1px solid #292929;
    margin-bottom: 30px;
}
.nav-logo {
    color: #E50914;
    font-size: 23px;
    font-weight: 900;
    letter-spacing: 2px;
}
.nav-links {
    display: flex;
    gap: 30px;
    color: #dddddd;
    font-size: 14px;
    font-weight: 600;
}
.nav-highlight {
    color: white;
    border-bottom: 2px solid #E50914;
    padding-bottom: 7px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="top-navigation">
    <div class="nav-logo">NETFLIX DISCOVERY</div>
    <div class="nav-links">
        <span class="nav-highlight">HOME</span>
        <span>EXPLORE</span>
        <span>MY DISCOVERY</span>
    </div>
</div>
""", unsafe_allow_html=True)

# CINEMATIC HERO BANNER
st.markdown("""
<div class="hero">
    <div class="hero-label">YOUR NEXT WATCH STARTS HERE</div>
    <h1>Discover stories<br>worth watching.</h1>
    <p>
        Explore movies and TV shows through intelligent
        content-based recommendations. Find titles that
        share similar genres and story descriptions.
    </p>
    <div class="hero-note">
        MOVIES &nbsp; • &nbsp; TV SHOWS &nbsp; • &nbsp; ENDLESS DISCOVERY
    </div>
</div>
""", unsafe_allow_html=True)

# EXPLORE GENRES


# EXPLORE GENRES

st.markdown("""
<style>
.genre-heading {
    color: white;
    font-size: 25px;
    font-weight: 800;
    margin-top: 35px;
    margin-bottom: 8px;
}

.genre-subtitle {
    color: #999999;
    font-size: 14px;
    margin-bottom: 20px;
}

.genre-card {
    height: 160px;
    border-radius: 13px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    background-size: cover;
    background-position: center;
    border: 1px solid #333333;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.genre-card:hover {
    transform: translateY(-5px);
    border-color: #E50914;
}

.genre-name {
    color: white;
    font-size: 18px;
    font-weight: 800;
    text-shadow: 0 2px 5px black;
}

.genre-note {
    color: #eeeeee;
    font-size: 11px;
    margin-top: 5px;
    text-shadow: 0 2px 5px black;
}

.genre-action {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?w=600");
}

.genre-drama {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=600");
}

.genre-comedy {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1527224857830-43a7acc85260?w=600");
}

.genre-thriller {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1519608487953-e999c86e7455?w=600");
}

.genre-romance {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1516589178581-6cd7833ae3b2?w=600");
}

.genre-documentary {
    background-image: linear-gradient(to top, rgba(0,0,0,0.95), transparent),
    url("https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=600");
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="genre-heading">Explore Genres</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="genre-subtitle">Find stories across different worlds and categories.</div>',
    unsafe_allow_html=True
)

genres = [
    ("ACTION", "High energy. Big adventures.", "genre-action"),
    ("DRAMA", "Stories that move you.", "genre-drama"),
    ("COMEDY", "A little laughter goes far.", "genre-comedy"),
    ("THRILLER", "Keep guessing until the end.", "genre-thriller"),
    ("ROMANCE", "Stories of love and connection.", "genre-romance"),
    ("DOCUMENTARY", "Discover the real world.", "genre-documentary")
]

genre_columns = st.columns(6)

for i, (genre, description, image_class) in enumerate(genres):
    with genre_columns[i]:
        st.markdown(f"""
        <div class="genre-card {image_class}">
            <div class="genre-name">{genre}</div>
            <div class="genre-note">{description}</div>
        </div>
        """, unsafe_allow_html=True)

# TITLE SELECTION SECTION
st.markdown(
    '<div class="section-heading">Find Your Next Favourite</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Choose a title you already enjoy. We will find ten similar titles from the catalogue.'
    '</div>',
    unsafe_allow_html=True
)

selected_title = st.selectbox(
    "SELECT A MOVIE OR TV SHOW",
    sorted(df["title"].dropna().unique())
)

if st.button("DISCOVER SIMILAR TITLES"):

    recommendations = recommend_titles(selected_title)

    if recommendations.empty:
        st.warning("No recommendations found for this title.")

    else:
        st.markdown(
            '<div class="section-heading">Recommended For You</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Ten titles selected using genre and description similarity.'
            '</div>',
            unsafe_allow_html=True
        )

        
        # Display recommendations in two columns
        for start in range(0, len(recommendations), 2):

            columns = st.columns(2)

            for offset, column in enumerate(columns):

                index = start + offset

                if index < len(recommendations):

                    row = recommendations.iloc[index]

                    with column:

                        st.markdown(f"""<div style="
background: linear-gradient(145deg, #292929, #151515);
border: 1px solid #444444;
border-left: 4px solid #E50914;
border-radius: 12px;
padding: 24px;
min-height: 270px;
margin-bottom: 22px;
box-shadow: 0 8px 25px rgba(0,0,0,0.35);
">
<div style="color:#E50914; font-size:11px; font-weight:bold; letter-spacing:2px;">
RECOMMENDATION {index + 1:02d}
</div>
<h3 style="color:white; font-size:21px; margin-top:15px;">
{row['title']}
</h3>
<div style="color:#e85b63; font-size:12px; font-weight:bold; margin-bottom:15px;">
{row['listed_in']}
</div>
<p style="color:#cccccc; font-size:13px; line-height:1.7;">
{row['description']}
</p>
<div style="color:white; font-size:12px; font-weight:bold; border-top:1px solid #444444; padding-top:12px;">
SIMILARITY SCORE: {row['similarity_score']}
</div>
</div>""", unsafe_allow_html=True)


# FOOTER
st.markdown("""
<div class="footer">
    NETFLIX DISCOVERY &nbsp; | &nbsp; CONTENT-BASED RECOMMENDATION SYSTEM
</div>
""", unsafe_allow_html=True)
