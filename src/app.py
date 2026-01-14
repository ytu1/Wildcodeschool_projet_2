import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os
import requests
from dotenv import load_dotenv # Nécessaire pour lire le fichier .env

# --- CONFIGURATION ---
# On charge les variables du fichier .env
load_dotenv()

# On configure la page
st.set_page_config(page_title="Ciné Creuse", page_icon="🎬", layout="wide")

# On récupère la clé API de manière sécurisée
API_KEY = os.getenv("TMDB_API_KEY")

# --- FONCTIONS ---

@st.cache_data
def load_data():
    # Chemin vers le CSV
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')
    
    if not os.path.exists(file_path):
        return None, None
        
    df = pd.read_csv(file_path)
    
    # Préparation IA
    df['genres_list'] = df['genres'].str.split(',')
    df_genres = df['genres'].str.get_dummies(sep=',')
    X = pd.concat([df_genres, df[['startYear', 'runtimeMinutes', 'averageRating']]], axis=1)
    X = X.fillna(0)
    return df, X

def fetch_poster(tconst):
    """Récupère l'affiche via l'API TMDB"""
    if not API_KEY:
        return "https://via.placeholder.com/500x750?text=Clé+API+Manquante"
        
    url = f"https://api.themoviedb.org/3/find/{tconst}"
    params = {"api_key": API_KEY, "external_source": "imdb_id"}
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        if data.get("movie_results"):
            poster_path = data["movie_results"][0]["poster_path"]
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except:
        pass
    return "https://via.placeholder.com/500x750?text=Image+Introuvable"

# --- INTERFACE ---

st.title("🎬 Ciné Creuse : L'Expérience Visuelle")
st.markdown("### Découvrez les films recommandés pour votre cinéma.")

df, X = load_data()

if df is not None:
    # Entraînement Modèle
    model = NearestNeighbors(n_neighbors=4, metric='cosine', algorithm='brute')
    model.fit(X)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        film_choisi = st.selectbox("Sélectionnez un film référence :", df['primaryTitle'].sort_values().unique())
    with col2:
        st.write("")
        st.write("")
        bouton = st.button("🔍 Lancer la recherche", type="primary")

    if bouton:
        idx = df[df['primaryTitle'] == film_choisi].index[0]
        distances, indices = model.kneighbors([X.iloc[idx]])
        
        st.markdown("---")
        st.success(f"Recommandations basées sur **{film_choisi}** :")
        
        cols = st.columns(3)
        for i in range(1, 4):
            voisin_idx = indices[0][i]
            film = df.iloc[voisin_idx]
            
            poster = fetch_poster(film['tconst'])
            
            with cols[i-1]:
                st.image(poster, use_container_width=True)
                st.subheader(film['primaryTitle'])
                st.write(f"⭐ **{film['averageRating']}** | 📅 {int(film['startYear'])}")
                st.caption(f"Genre : {film['genres']}")

else:
    st.error("❌ Fichier CSV introuvable !")