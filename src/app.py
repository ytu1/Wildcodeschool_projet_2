import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os
import requests
from dotenv import load_dotenv

# --- CONFIGURATION INITIALE ---
load_dotenv()
st.set_page_config(page_title="Ciné Creuse", page_icon="🍿", layout="wide")

# CSS pour améliorer les cartes
# ... tes imports ...

# Fonction pour charger le CSS externe
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# On charge la configuration de la page
st.set_page_config(page_title="Ciné Creuse", page_icon="🍿", layout="wide")

# On récupère le chemin absolu pour éviter les erreurs de "fichier introuvable"
current_dir = os.path.dirname(os.path.abspath(__file__))
css_path = os.path.join(current_dir, '..', 'assets', 'style.css')

# On applique le style
try:
    local_css(css_path)
except FileNotFoundError:
    st.warning("⚠️ Fichier style.css introuvable. Le design sera par défaut.")

# ... la suite de ton code (API_KEY, load_data, etc.) ...
API_KEY = os.getenv("TMDB_API_KEY")

# --- MEMOIRE ---
if 'film_selectionne' not in st.session_state:
    st.session_state.film_selectionne = None

# --- FONCTIONS ---

@st.cache_data
def load_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')
    
    if not os.path.exists(file_path):
        return None, None
        
    df = pd.read_csv(file_path)
    
    # Conversion numérique propre
    cols_num = ['numVotes', 'startYear', 'runtimeMinutes', 'averageRating']
    for col in cols_num:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Préparation IA
    df['genres_list'] = df['genres'].str.split(',')
    df_genres = df['genres'].str.get_dummies(sep=',')
    X = pd.concat([df_genres, df[['startYear', 'runtimeMinutes', 'averageRating']]], axis=1)
    X = X.fillna(0)
    return df, X

def fetch_poster(tconst):
    """Renvoie l'URL de l'affiche ou None si introuvable"""
    if not API_KEY: return None
    
    try:
        url = f"https://api.themoviedb.org/3/find/{tconst}"
        params = {"api_key": API_KEY, "external_source": "imdb_id"}
        response = requests.get(url, params=params, timeout=1.5)
        data = response.json()
        if data.get("movie_results"):
            path = data["movie_results"][0]["poster_path"]
            if path: 
                return f"https://image.tmdb.org/t/p/w500{path}"
    except:
        pass
    return None # Renvoie RIEN si pas d'image (permet le filtrage)

def format_infos(row):
    """Crée une petite phrase d'info : 2010 | 1h45 | 8.5"""
    annee = int(row['startYear']) if row['startYear'] > 0 else "?"
    duree = f"{int(row['runtimeMinutes'])} min" if row['runtimeMinutes'] > 0 else ""
    note = f"⭐ {row['averageRating']}"
    return f"{annee} • {duree} • {note}"

def afficher_categorie(titre_categorie, df_source, genre_filtre=None):
    """Affiche 5 films, mais saute ceux qui n'ont pas d'image"""
    st.subheader(titre_categorie)
    
    # 1. Filtrage
    if genre_filtre:
        films = df_source[df_source['genres'].str.contains(genre_filtre, na=False)]
    else:
        films = df_source
        
    # 2. Tri et Sélection large (on en prend 20 pour être sûr d'en trouver 5 avec image)
    # On filtre aussi numVotes > 200 pour éviter les films trop obscurs
    candidates = films[films['numVotes'] > 200].sort_values(by='averageRating', ascending=False).head(20)
    
    cols = st.columns(5)
    compteur_affiches = 0
    
    # 3. La boucle de vérification
    for index, film in candidates.iterrows():
        # Si on a déjà rempli les 5 colonnes, on arrête
        if compteur_affiches >= 5:
            break
            
        poster = fetch_poster(film['tconst'])
        
        # Si l'image existe, on affiche
        if poster:
            with cols[compteur_affiches]:
                st.image(poster, use_container_width=True)
                st.markdown(f"**{film['primaryTitle']}**") # Titre en gras
                st.caption(format_infos(film)) # Année - Durée - Note
                
                cle_unique = f"btn_{titre_categorie}_{film['tconst']}".replace(" ", "_")
                if st.button("Voir", key=cle_unique):
                    st.session_state.film_selectionne = film['primaryTitle']
                    st.rerun()
            
            compteur_affiches += 1

# --- APPLICATION ---

df, X = load_data()

if df is not None:
    model = NearestNeighbors(n_neighbors=4, metric='cosine', algorithm='brute')
    model.fit(X)

    col_titre = st.columns([1])[0]
    with col_titre:
        st.title("🎬 Ciné Creuse Streaming")

    # --- MODE FICHE FILM (Recommandations) ---
    if st.session_state.film_selectionne:
        if st.button("⬅️ Retour au catalogue", type="secondary"):
            st.session_state.film_selectionne = None
            st.rerun()
            
        st.markdown("---")
        
        # Récupération infos film choisi
        row_film = df[df['primaryTitle'] == st.session_state.film_selectionne].iloc[0]
        poster_main = fetch_poster(row_film['tconst'])
        
        col_gauche, col_droite = st.columns([1, 3])
        with col_gauche:
            if poster_main: st.image(poster_main)
        with col_droite:
            st.header(row_film['primaryTitle'])
            st.subheader(format_infos(row_film))
            st.write(f"**Genres :** {row_film['genres'].replace(',', ', ')}")
            st.success("👇 Films recommandés pour vous :")

        # Calcul voisins
        try:
            idx_film = df[df['primaryTitle'] == st.session_state.film_selectionne].index[0]
            distances, indices = model.kneighbors([X.iloc[idx_film]])
            
            cols = st.columns(3)
            for i in range(1, 4):
                idx_voisin = indices[0][i]
                film = df.iloc[idx_voisin]
                poster = fetch_poster(film['tconst'])
                
                with cols[i-1]:
                    if poster: st.image(poster, use_container_width=True)
                    st.subheader(film['primaryTitle'])
                    st.caption(format_infos(film))
        except:
            st.error("Erreur de calcul des voisins.")

    # --- MODE ACCUEIL (Catalogue) ---
    else:
        st.markdown("### 🔥 Tendances")
        # Top Populaire (vote count)
        top_pop = df.sort_values(by='numVotes', ascending=False).head(15)
        
        cols = st.columns(5)
        count = 0
        for i, film in top_pop.iterrows():
            if count >= 5: break
            poster = fetch_poster(film['tconst'])
            if poster:
                with cols[count]:
                    st.image(poster, use_container_width=True)
                    st.markdown(f"**{film['primaryTitle']}**")
                    st.caption(format_infos(film))
                    if st.button("Voir", key=f"top_{film['tconst']}"):
                        st.session_state.film_selectionne = film['primaryTitle']
                        st.rerun()
                count += 1
        
        st.markdown("---")
        afficher_categorie("🔫 Action", df, "Action")
        st.markdown("---")
        afficher_categorie("😂 Comédies", df, "Comedy")
        st.markdown("---")
        afficher_categorie("🛸 Science-Fiction", df, "Sci-Fi")

else:
    st.error("CSV introuvable.")