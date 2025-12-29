import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# CONFIG
# =====================================================

TMDB_API_KEY = "7ecfad9ffa98274e0e5e9c447587e168"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

st.set_page_config(
    page_title="Bollywood Movie Recommendation",
    layout="centered"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    df = pd.read_csv("finalmaster_dataset_movie_cleaned.csv")
    df['title'] = df['title'].fillna('').str.lower()
    df['genres'] = df['genres'].fillna('').str.lower()
    df['cast'] = df['cast'].fillna('').str.lower()
    return df

df = load_data()

# =====================================================
# FEATURE ENGINEERING
# =====================================================

df['combined_features'] = df['genres'] + " " + df['cast']

tfidf_genre = TfidfVectorizer(stop_words='english')
tfidf_cast = TfidfVectorizer(stop_words='english')

genre_matrix = tfidf_genre.fit_transform(df['genres'])
cast_matrix = tfidf_cast.fit_transform(df['cast'])

genre_similarity = cosine_similarity(genre_matrix)
cast_similarity = cosine_similarity(cast_matrix)

# =====================================================
# RECOMMENDATION FUNCTION
# =====================================================

def recommend(movie_title, top_n=10, mode="genre"):
    movie_title = movie_title.lower()

    if movie_title not in df['title'].values:
        return None

    idx = df[df['title'] == movie_title].index[0]
    sim_matrix = genre_similarity if mode == "genre" else cast_similarity

    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i, score in scores:
        if i == idx:
            continue

        recommendations.append({
            "title": df.iloc[i]['title'],
            "genres": df.iloc[i]['genres'],
            "cast": df.iloc[i]['cast'],
            "rating": df.iloc[i]['rating'],
            "similarity": round(score * 100, 2)
        })

        if len(recommendations) == top_n:
            break

    return recommendations

# =====================================================
# TMDB POSTER FETCH
# =====================================================

def get_poster(movie_title):
    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": movie_title
    }

    response = requests.get(url, params=params).json()

    if response.get("results"):
        poster_path = response["results"][0].get("poster_path")
        if poster_path:
            return IMAGE_BASE_URL + poster_path

    return None

# =====================================================
# UI
# =====================================================

st.title("🎬 Bollywood Movie Recommendation System")
st.markdown("Find similar movies using **genre** or **actor similarity**.")

movie_name = st.text_input("🎥 Enter a movie name")

recommend_type = st.radio(
    "Choose recommendation type",
    ["Genre Based", "Actor Based"]
)

if st.button("Recommend"):
    if not movie_name.strip():
        st.warning("Please enter a movie name.")
    else:
        mode = "genre" if recommend_type == "Genre Based" else "actor"
        results = recommend(movie_name, mode=mode)

        if not results:
            st.error("Movie not found.")
        else:
            st.success(f"Top {len(results)} recommendations for '{movie_name.title()}'")

            for r in results:
                poster = get_poster(r["title"])

                if poster:
                    st.image(poster, width=220)

                st.markdown(f"### 🎬 {r['title']}")
                st.write(f"**Genres:** {r['genres']}")
                st.write(f"**Cast:** {r['cast']}")
                st.write(f"⭐ **Rating:** {r['rating']}")
                st.write(f"🎯 **Similarity:** {r['similarity']}%")
                st.divider()