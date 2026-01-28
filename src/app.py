import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os
import requests
from dotenv import load_dotenv

# --- CONFIGURATION INITIALE ---
load_dotenv()
st.set_page_config(page_title="Ciné Creuse", page_icon="🍿", layout="wide")

# --- CHARGEMENT DU CSS EXTERNE ---
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# On calcule le chemin vers le dossier assets
current_dir = os.path.dirname(os.path.abspath(__file__))
css_path = os.path.join(current_dir, '..', 'assets', 'style.css')

# On charge le style
try:
    local_css(css_path)
except FileNotFoundError:
    st.warning("⚠️ Fichier style.css introuvable. Vérifiez le dossier 'assets'.")

API_KEY = os.getenv("TMDB_API_KEY")

# --- GESTION DE LA MÉMOIRE ---
if 'film_selectionne' not in st.session_state:
    st.session_state.film_selectionne = None

# --- FONCTIONS ---

@st.cache_data
def load_data():
    file_path = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')
    
    if not os.path.exists(file_path):
        return None, None
        
    df = pd.read_csv(file_path)
    
    cols_num = ['numVotes', 'startYear', 'runtimeMinutes', 'averageRating']
    for col in cols_num:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['genres_list'] = df['genres'].str.split(',')
    df_genres = df['genres'].str.get_dummies(sep=',')
    X = pd.concat([df_genres, df[['startYear', 'runtimeMinutes', 'averageRating']]], axis=1)
    X = X.fillna(0)
    return df, X

def fetch_tmdb_data(tconst):
    """Récupère Image + Synopsis"""
    default_data = {'poster': None, 'overview': "Aucun résumé disponible."}
    if not API_KEY: return default_data
    
    try:
        url = f"https://api.themoviedb.org/3/find/{tconst}"
        params = {"api_key": API_KEY, "external_source": "imdb_id", "language": "fr-FR"}
        
        response = requests.get(url, params=params, timeout=1.5)
        data = response.json()
        
        if data.get("movie_results"):
            result = data["movie_results"][0]
            poster_path = result.get("poster_path")
            overview = result.get("overview")
            
            # Fallback anglais si pas de français
            if not overview:
                params.pop("language")
                retry = requests.get(url, params=params).json()
                if retry.get("movie_results"):
                    overview = retry["movie_results"][0].get("overview")

            full_poster = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None
            return {'poster': full_poster, 'overview': overview if overview else "Résumé non disponible."}
    except:
        pass
    return default_data

def format_infos(row):
    annee = int(row['startYear']) if row['startYear'] > 0 else "?"
    duree = f"{int(row['runtimeMinutes'])} min" if row['runtimeMinutes'] > 0 else ""
    note = f"⭐ {row['averageRating']}/10"
    return f"{annee} • {duree} • {note}"

def afficher_categorie(titre_categorie, df_source, genre_filtre=None):
    st.subheader(titre_categorie)
    if genre_filtre:
        films = df_source[df_source['genres'].str.contains(genre_filtre, na=False)]
    else:
        films = df_source
        
    candidates = films[films['numVotes'] > 200].sort_values(by='averageRating', ascending=False).head(15)
    cols = st.columns(5)
    compteur_affiches = 0
    
    for index, film in candidates.iterrows():
        if compteur_affiches >= 5: break
        tmdb_info = fetch_tmdb_data(film['tconst'])
        poster = tmdb_info['poster']
        
        if poster:
            with cols[compteur_affiches]:
                st.image(poster, use_container_width=True)
                st.markdown(f"**{film['primaryTitle']}**")
                cle_unique = f"btn_{titre_categorie}_{film['tconst']}".replace(" ", "_")
                if st.button("Voir 👀", key=cle_unique):
                    st.session_state.film_selectionne = film['primaryTitle']
                    st.rerun()
            compteur_affiches += 1

# --- LE CŒUR DE L'APP ---

df, X = load_data()

if df is not None:
    model = NearestNeighbors(n_neighbors=4, metric='cosine', algorithm='brute')
    model.fit(X)

    st.title("🎬 Ciné Creuse Streaming")

    # --- NOUVEAU : BARRE DE RECHERCHE ---
    # On crée une liste avec une option vide au début
    liste_films = [""] + list(df['primaryTitle'].sort_values().unique())
    
    # On crée 3 colonnes : [Vide] - [Barre de recherche] - [Vide]
    # La colonne du milieu (2) est deux fois plus large que les bords (1)
    col_vide_gauche, col_recherche, col_vide_droite = st.columns([1, 2, 1])
    
    with col_recherche:
        film_recherche = st.selectbox(
            "🔍 Rechercher un film...",
            options=liste_films,
            index=0,
            placeholder="Tapez le titre d'un film..."
        )

    if film_recherche and film_recherche != "":
        st.session_state.film_selectionne = film_recherche
        # On force pas le rerun ici car streamlit le fait automatiquement au changement de selectbox

    # --- MODE DÉTAILS FILM ---
    if st.session_state.film_selectionne:
        if st.button("⬅️ Retourner au catalogue"):
            st.session_state.film_selectionne = None
            st.rerun()
            
        row_film = df[df['primaryTitle'] == st.session_state.film_selectionne].iloc[0]
        tmdb_data = fetch_tmdb_data(row_film['tconst'])
        
        # Le bloc HTML avec les classes CSS définies dans style.css
        st.markdown('<div class="movie-hero">', unsafe_allow_html=True)
        col1, col2 = st.columns([1, 2])
        with col1:
            if tmdb_data['poster']: st.image(tmdb_data['poster'], use_container_width=True)
        with col2:
            st.markdown(f"## {row_film['primaryTitle']}")
            st.markdown(f"#### {format_infos(row_film)}")
            st.markdown(f"**Genres :** `{row_film['genres'].replace(',', ' | ')}`")
            st.markdown("### 📝 Synopsis")
            st.markdown(f'<p class="movie-synopsis">{tmdb_data["overview"]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("🧐 Vous aimerez aussi...")
        
        try:
            idx_film = df[df['primaryTitle'] == st.session_state.film_selectionne].index[0]
            distances, indices = model.kneighbors([X.iloc[idx_film]])
            cols = st.columns(3)
            for i in range(1, 4):
                idx_voisin = indices[0][i]
                film = df.iloc[idx_voisin]
                data_voisin = fetch_tmdb_data(film['tconst'])
                with cols[i-1]:
                    if data_voisin['poster']: st.image(data_voisin['poster'], use_container_width=True)
                    st.markdown(f"**{film['primaryTitle']}**")
                    st.caption(format_infos(film))
                    if st.button(f"Voir ce film", key=f"rec_{film['tconst']}"):
                        st.session_state.film_selectionne = film['primaryTitle']
                        st.rerun()
        except:
            st.error("Erreur de recommandation.")

    # --- MODE ACCUEIL ---
    else:
        st.markdown("### 🔥 Tendances du moment")
        top_pop = df.sort_values(by='numVotes', ascending=False).head(20)
        cols = st.columns(5)
        count = 0
        for i, film in top_pop.iterrows():
            if count >= 5: break
            data = fetch_tmdb_data(film['tconst'])
            if data['poster']:
                with cols[count]:
                    st.image(data['poster'], use_container_width=True)
                    st.markdown(f"**{film['primaryTitle']}**")
                    if st.button("Détails", key=f"top_{film['tconst']}"):
                        st.session_state.film_selectionne = film['primaryTitle']
                        st.rerun()
                count += 1
        
        st.markdown("---")
        afficher_categorie("💥 Action", df, "Action")
        st.markdown("---")
        afficher_categorie("🤡 Comédies", df, "Comedy")
        st.markdown("---")
        afficher_categorie("🚀 Sci-Fi", df, "Sci-Fi")
else:
    st.error("Données introuvables.")