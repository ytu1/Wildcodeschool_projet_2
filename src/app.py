import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os
import requests
from dotenv import load_dotenv

# Import du module local pour la page d'analyse (fichier src/analyse.py)
import analyse 

# =============================================================================
# 1. CONFIGURATION & SETUP
# =============================================================================

# Chargement des variables d'environnement (pour la clé API TMDB sécurisée)
load_dotenv()

# Configuration de la page Streamlit (Titre, favicon, layout large)
st.set_page_config(page_title="Ciné Creuse", page_icon="🍿", layout="wide")

# Récupération de la clé API depuis le fichier .env
API_KEY = os.getenv("TMDB_API_KEY")

# --- CHARGEMENT DU CSS (STYLE VISUEL) ---
def local_css(file_name):
    """
    Injecte du code CSS personnalisé dans l'application Streamlit.
    """
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Gestion dynamique des chemins de fichiers (pour éviter les erreurs "File not found")
current_dir = os.path.dirname(os.path.abspath(__file__))
css_path = os.path.join(current_dir, '..', 'assets', 'style.css')

try:
    local_css(css_path)
except FileNotFoundError:
    st.warning("⚠️ Fichier style.css introuvable. L'interface sera standard.")


# =============================================================================
# 2. GESTION DE L'ÉTAT (SESSION STATE)
# =============================================================================
# Streamlit recharge le script à chaque clic. Le Session State permet de 
# garder en mémoire le film sélectionné malgré les rechargements.
if 'film_selectionne' not in st.session_state:
    st.session_state.film_selectionne = None


# =============================================================================
# 3. ETL & PRÉPARATION DES DONNÉES (BACKEND)
# =============================================================================

@st.cache_data
def load_data():
    """
    Charge, nettoie et prépare les données pour le Machine Learning.
    Utilise @st.cache_data pour ne faire ce calcul qu'une seule fois (performance).
    
    Returns:
        df (DataFrame): Les données complètes pour l'affichage.
        X (DataFrame): La matrice numérique pour l'algorithme des plus proches voisins.
    """
    file_path = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')
    
    # Sécurité si le fichier n'existe pas encore
    if not os.path.exists(file_path):
        return None, None
        
    df = pd.read_csv(file_path)
    
    # Conversion des colonnes numériques (gestion des erreurs de typage)
    cols_num = ['numVotes', 'startYear', 'runtimeMinutes', 'averageRating']
    for col in cols_num:
        if col in df.columns:
            # 'coerce' transforme les erreurs en NaN, puis on remplace par 0
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # --- PRÉPARATION ML (One-Hot Encoding) ---
    # On transforme la liste des genres "Action,Comedy" en colonnes binaires (0 ou 1)
    # Ex: Film A -> [Action=1, Comedy=1, Drama=0]
    df_genres = df['genres'].str.get_dummies(sep=',')
    
    # Création de la matrice X : On combine les Genres + Année + Durée + Note
    X = pd.concat([df_genres, df[['startYear', 'runtimeMinutes', 'averageRating']]], axis=1)
    X = X.fillna(0)
    
    return df, X

def fetch_tmdb_data(tconst):
    """
    Interroge l'API TMDB pour récupérer l'affiche et le synopsis.
    Utilise l'ID IMDb (tconst) pour faire la correspondance.
    """
    default_data = {'poster': None, 'overview': "Aucun résumé disponible."}
    if not API_KEY: return default_data
    
    try:
        # Endpoint 'find' de TMDB : permet de chercher par ID externe (IMDb)
        url = f"https://api.themoviedb.org/3/find/{tconst}"
        params = {"api_key": API_KEY, "external_source": "imdb_id", "language": "fr-FR"}
        
        response = requests.get(url, params=params, timeout=1.5)
        data = response.json()
        
        if data.get("movie_results"):
            result = data["movie_results"][0]
            poster_path = result.get("poster_path")
            overview = result.get("overview")
            
            # Fallback : Si pas de résumé en FR, on tente en Anglais
            if not overview:
                params.pop("language")
                retry = requests.get(url, params=params).json()
                if retry.get("movie_results"):
                    overview = retry["movie_results"][0].get("overview")
            
            # Construction de l'URL complète de l'image
            full_poster = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None
            return {'poster': full_poster, 'overview': overview if overview else "Résumé non disponible."}
    except:
        # En cas de panne API ou timeout, on ne plante pas l'app, on renvoie le défaut
        pass
    return default_data

def format_infos(row):
    """Formate joliment les infos principales d'un film pour l'affichage."""
    annee = int(row['startYear']) if row['startYear'] > 0 else "?"
    duree = f"{int(row['runtimeMinutes'])} min" if row['runtimeMinutes'] > 0 else ""
    note = f"⭐ {row['averageRating']}/10"
    return f"{annee} • {duree} • {note}"


# =============================================================================
# COMPOSANTS D'INTERFACE (FRONTEND)
# =============================================================================

def afficher_categorie(titre_categorie, df_source, genre_filtre=None):
    """
    Affiche une ligne horizontale de 5 films pour une catégorie donnée (Accueil).
    """
    st.subheader(titre_categorie)
    
    # Filtre par genre si spécifié
    if genre_filtre:
        films = df_source[df_source['genres'].str.contains(genre_filtre, na=False)]
    else:
        films = df_source
        
    # Sélection des meilleurs films (Votes > 200, triés par note)
    candidates = films[films['numVotes'] > 200].sort_values(by='averageRating', ascending=False).head(15)
    
    cols = st.columns(5)
    compteur_affiches = 0
    
    for index, film in candidates.iterrows():
        if compteur_affiches >= 5: break # On s'arrête à 5 affiches
        
        # Récupération image API
        tmdb_info = fetch_tmdb_data(film['tconst'])
        poster = tmdb_info['poster']
        
        if poster:
            with cols[compteur_affiches]:
                st.image(poster, use_container_width=True)
                st.markdown(f"**{film['primaryTitle']}**")
                
                # Clé unique pour le bouton (obligatoire dans Streamlit dans une boucle)
                cle_unique = f"btn_{titre_categorie}_{film['tconst']}".replace(" ", "_")
                
                if st.button("Voir 👀", key=cle_unique):
                    st.session_state.film_selectionne = film['primaryTitle']
                    st.rerun() # Force le rechargement pour afficher les détails
            
            compteur_affiches += 1


# =============================================================================
#  NAVIGATION & MAIN APP
# =============================================================================

# --- BARRE LATÉRALE (SIDEBAR) ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2503/2503508.png", width=100)
st.sidebar.title("Menu")
page = st.sidebar.radio("Aller vers :", ["🍿 Recommandation", "📊 Analyse & Stats"])

# Chargement des données UNE SEULE FOIS pour les deux pages
df, X = load_data()

# --- ROUTAGE DES PAGES ---

if page == "📊 Analyse & Stats":
    # Délégation de l'affichage au script externe (src/analyse.py)
    analyse.app(df)

elif page == "🍿 Recommandation":
    
    # Vérification que les données sont bien chargées
    if df is not None:
        
        # --- INITIALISATION DU MODÈLE (IA) ---
        # KNN avec distance Cosinus (idéal pour la similarité textuelle/catégorielle)
        model = NearestNeighbors(n_neighbors=4, metric='cosine', algorithm='brute')
        model.fit(X) # Entraînement sur la matrice préparée

        st.title("🎬 Ciné Creuse Streaming")

        # --- BARRE DE RECHERCHE ---
        liste_films = [""] + list(df['primaryTitle'].sort_values().unique())
        col_vide_gauche, col_recherche, col_vide_droite = st.columns([1, 2, 1])
        
        with col_recherche:
            film_recherche = st.selectbox("🔍 Rechercher un film...", options=liste_films, index=0)

        # Si l'utilisateur sélectionne un film dans la liste, on met à jour l'état
        if film_recherche and film_recherche != "":
            st.session_state.film_selectionne = film_recherche

        # --- VUE 1 : DÉTAILS D'UN FILM (Si un film est sélectionné) ---
        if st.session_state.film_selectionne:
            
            # Bouton retour
            if st.button("⬅️ Retourner au catalogue"):
                st.session_state.film_selectionne = None
                st.rerun()
            
            # Récupération des données du film sélectionné
            row_film = df[df['primaryTitle'] == st.session_state.film_selectionne].iloc[0]
            tmdb_data = fetch_tmdb_data(row_film['tconst'])
            
            # Affichage "Héro" (Affiche + Résumé)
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

            # --- SYSTEME DE RECOMMANDATION (Le coeur de l'IA) ---
            st.markdown("---")
            st.subheader("🧐 Vous aimerez aussi...")
            
            try:
                # 1. On trouve l'index du film actuel dans le DataFrame
                idx_film = df[df['primaryTitle'] == st.session_state.film_selectionne].index[0]
                
                # 2. On demande au modèle les voisins les plus proches
                distances, indices = model.kneighbors([X.iloc[idx_film]])
                
                # 3. On affiche les recommandations (on commence à 1 car 0 est le film lui-même)
                cols = st.columns(3)
                for i in range(1, 4):
                    idx_voisin = indices[0][i]
                    film = df.iloc[idx_voisin]
                    data_voisin = fetch_tmdb_data(film['tconst'])
                    
                    with cols[i-1]:
                        if data_voisin['poster']: st.image(data_voisin['poster'], use_container_width=True)
                        st.markdown(f"**{film['primaryTitle']}**")
                        
                        # Bouton pour naviguer vers la recommandation
                        if st.button(f"Voir ce film", key=f"rec_{film['tconst']}"):
                            st.session_state.film_selectionne = film['primaryTitle']
                            st.rerun()
            except:
                st.error("Erreur de recommandation (Données insuffisantes pour ce film).")

        # --- VUE 2 : ACCUEIL / CATALOGUE (Si aucun film sélectionné) ---
        else:
            st.markdown("### 🔥 Tendances du moment")
            # Top 20 par nombre de votes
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
            
            # Affichage par catégories
            st.markdown("---")
            afficher_categorie("💥 Action", df, "Action")
            st.markdown("---")
            afficher_categorie("🤡 Comédies", df, "Comedy")
            st.markdown("---")
            afficher_categorie("🚀 Sci-Fi", df, "Sci-Fi")
            
    else:
        st.error("ERREUR CRITIQUE : Données introuvables. Vérifiez le fichier CSV dans data/processed/.")