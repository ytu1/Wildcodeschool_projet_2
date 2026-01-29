import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# =============================================================================
# CONFIGURATION DES CHEMINS (Fichiers)
# =============================================================================
# Utilisation de os.path pour garantir la compatibilité Windows/Mac/Linux
current_dir = os.path.dirname(os.path.abspath(__file__))

# Fichier source (IMDb brut) - Souvent volumineux
RAW_DATA_PATH = os.path.join(current_dir, '..', 'data', 'raw', 'data.tsv')

# Fichier de sortie (Nettoyé) - Optimisé pour l'app
PROCESSED_DATA_PATH = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')


# =============================================================================
# FONCTION PRINCIPALE D'AFFICHAGE (FRONTEND)
# =============================================================================

def app(df_actuel):
    """
    Gère l'affichage de l'onglet 'Analyse & Stats'.
    Affiche les KPIs, les graphiques et le rapport textuel.
    
    Args:
        df_actuel (pd.DataFrame): Le dataframe déjà chargé et nettoyé depuis app.py
    """
    st.markdown("## 📊 Analyse & Statistiques")
    
    # --- 1. KPIs (Indicateurs Clés de Performance) ---
    st.markdown("### 📈 Vue d'ensemble du catalogue")
    
    if df_actuel is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Films disponibles", len(df_actuel))
        # Calcul de la moyenne arrondie à 2 décimales
        col2.metric("Note moyenne globale", f"{df_actuel['averageRating'].mean():.2f}/10")
        col3.metric("Année médiane", int(df_actuel['startYear'].median()))
    else:
        st.error("Aucune donnée chargée. Veuillez vérifier le fichier CSV.")
        return

    st.markdown("---")

    # --- 2. VISUALISATIONS GRAPHIQUES ---
    col_g, col_d = st.columns(2)
    
    # GRAPHIQUE 1 : Distribution des notes (Histogramme)
    with col_g:
        st.markdown("#### Distribution des notes")
        
        # Création de la figure Matplotlib
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        
        # Astuce UI : Fond transparent pour s'intégrer au thème sombre/clair de l'utilisateur
        fig1.patch.set_alpha(0) 
        ax1.patch.set_alpha(0)
        
        sns.histplot(df_actuel['averageRating'], bins=20, kde=True, color='#ff4b4b', ax=ax1)
        
        # Stylisation des axes en blanc pour la lisibilité sur thème sombre
        ax1.set_xlabel("Note IMDb", color='white')
        ax1.set_ylabel("Nombre de films", color='white')
        ax1.tick_params(colors='white')
        ax1.grid(axis='y', linestyle='--', alpha=0.3) # Grille discrète
        
        # Suppression des bordures (spines) disgracieuses
        for spine in ax1.spines.values():
            spine.set_edgecolor('white')
            
        st.pyplot(fig1)

    # GRAPHIQUE 2 : Top 10 Genres (Barplot)
    with col_d:
        st.markdown("#### Top 10 des Genres")
        
        # --- TRAITEMENT DES DONNÉES SPÉCIFIQUE AU GRAPHIQUE ---
        # Problème : Un film a "Action,Comedy". Il doit compter pour Action ET Comedy.
        # Solution : On split la chaîne, on 'stack' (empile) pour avoir une ligne par genre.
        genres_series = df_actuel['genres'].str.split(',', expand=True).stack().reset_index(level=1, drop=True)
        top_genres = genres_series.value_counts().head(10)
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_alpha(0)
        ax2.patch.set_alpha(0)

        # Palette 'viridis' pour un rendu professionnel
        sns.barplot(x=top_genres.values, y=top_genres.index, hue=top_genres.index, palette="viridis", legend=False, ax=ax2)
        
        ax2.set_xlabel("Nombre de films", color='white')
        ax2.tick_params(colors='white')
        
        for spine in ax2.spines.values():
            spine.set_edgecolor('white')

        st.pyplot(fig2)

    st.markdown("---")

    # ---  RAPPORT CLIENT (LIVRABLE ) ---
    # Utilisation d'un expander pour ne pas surcharger l'interface par défaut
    with st.expander("📄 Lire le Rapport Technique & Méthodologie"):
        st.markdown("""
        ### Rapport Technique et Stratégie de Données - Ciné Creuse
        
        **Date :** 24 Octobre 2023  
        **Objet :** Méthodologie de nettoyage et analyse du catalogue de films.

        #### 1. Introduction
        Dans le cadre du développement de l'application de recommandation "Ciné Creuse Streaming", nous avons procédé à l'analyse d'une base de données issue d'IMDb. Ce document justifie les choix techniques opérés pour garantir une expérience utilisateur fluide et pertinente.

        #### 2. Choix de Nettoyage (Data Cleaning)
        Pour transformer les données brutes en un catalogue exploitable, nous avons appliqué des filtres stricts :

        * **A. Suppression des œuvres mineures (Filtre de Popularité)**
            * *Action :* Exclusion des films ayant moins de **200 votes**.
            * *Justification :* Évite de recommander des films amateurs notés 10/10 par une seule personne. Ce seuil garantit une "preuve sociale".

        * **B. Cohérence Temporelle**
            * *Action :* Exclusion des films antérieurs à **1950**.
            * *Justification :* Concentre la puissance de calcul sur le cinéma moderne et contemporain, plus pertinent pour une plateforme grand public.

        * **C. Format Long Métrage**
            * *Action :* Exclusion des vidéos de moins de **45 minutes**.
            * *Justification :* L'objectif est de proposer des soirées ciné, pas des courts-métrages ou des clips.

        #### 3. Conclusions de l'Exploration
        L'analyse visuelle a permis d'orienter l'IA :
        1.  **Domination Drame/Comédie (40% du catalogue) :** L'IA doit être capable de distinguer les sous-genres pour ne pas noyer l'utilisateur.
        2.  **Biais de positivité (Moyenne à 6.5/10) :** Un film à 7/10 est "bon". L'interface ne doit pas pénaliser visuellement ces notes.
        3.  **Corrélation Durée/Qualité :** Les films les mieux notés durent souvent entre 90 et 140 min. Cette métrique est désormais prise en compte dans la recommandation.

        #### 4. Prochaines Étapes
        Les données propres (`movies_main.csv`) alimentent désormais le moteur de recherche, l'algorithme `Nearest Neighbors` et l'affichage des fiches.
        """)

    st.markdown("---")

    # --- 4. ZONE D'ADMINISTRATION (ETL) ---
    with st.expander("🛠️ Zone Admin : Relancer le nettoyage complet"):
        st.warning("Attention : Cette opération recharge le fichier brut (data.tsv) et écrase le fichier CSV actuel.")
        if st.button("Lancer le nettoyage des données"):
            clean_raw_data()


# =============================================================================
# PIPELINE DE NETTOYAGE DES DONNÉES (BACKEND ETL)
# =============================================================================

def clean_raw_data():
    """
    Pipeline ETL complet (Extract, Transform, Load).
    Lit le fichier TSV brut, nettoie les données, applique les règles métier
    et sauvegarde un CSV optimisé.
    """
    # st.status permet d'afficher les étapes de chargement à l'utilisateur
    status = st.status("Démarrage du processus de nettoyage...", expanded=True)
    
    try:
        # --- 1. EXTRACT (Chargement) ---
        status.write("⏳ Chargement du fichier raw data.tsv...")
        if not os.path.exists(RAW_DATA_PATH):
            status.update(label="Erreur : Fichier raw introuvable", state="error")
            st.error(f"Fichier introuvable : {RAW_DATA_PATH}. Veuillez placer le fichier IMDb dans data/raw/")
            return

        # low_memory=False évite les warnings sur les types mixtes dans les gros fichiers
        df = pd.read_csv(RAW_DATA_PATH, sep='\t', low_memory=False)
        status.write(f"✅ Chargé : {len(df)} lignes brutes.")

        # --- 2. TRANSFORM (Nettoyage & Filtrage) ---
        status.write("🧹 Nettoyage et filtrage en cours...")
        
        # Remplacement des valeurs manquantes IMDb (notées '\N') par NaN standard
        df = df.replace('\\N', np.nan)
        
        # Conversion des types (Object -> Numeric)
        cols_numeriques = ['startYear', 'runtimeMinutes', 'averageRating', 'numVotes']
        for col in cols_numeriques:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # FILTRES MÉTIER (Business Logic)
        # On ne garde que les films (pas les épisodes TV, shorts, etc.)
        if 'titleType' in df.columns:
            df_clean = df[df['titleType'] == 'movie'].copy()
        else:
            df_clean = df.copy()

        # Application des seuils définis dans le rapport
        df_clean = df_clean[df_clean['startYear'] >= 1950]      # Trop vieux
        df_clean = df_clean[df_clean['runtimeMinutes'] > 45]    # Trop court
        df_clean = df_clean[df_clean['numVotes'] >= 200]        # Pas assez populaire
        
        # Suppression des lignes incomplètes essentielles
        df_clean = df_clean.dropna(subset=['primaryTitle', 'genres', 'averageRating'])

        # --- 3. LOAD (Sauvegarde) ---
        status.write("💾 Sauvegarde du nouveau fichier CSV...")
        
        # On ne garde que les colonnes utiles pour l'appli (réduction taille fichier)
        cols_utiles = ['tconst', 'primaryTitle', 'startYear', 'runtimeMinutes', 'genres', 'averageRating', 'numVotes']
        
        # Création du dossier processed s'il n'existe pas
        os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
        
        df_clean[cols_utiles].to_csv(PROCESSED_DATA_PATH, index=False)
        
        status.update(label="Nettoyage terminé avec succès !", state="complete")
        st.success(f"Base de données mise à jour ! {len(df_clean)} films conservés. Rafraîchissez la page.")
        
        # Important : On vide le cache Streamlit pour forcer le rechargement des nouvelles données
        st.cache_data.clear()
        
    except Exception as e:
        status.update(label="Une erreur est survenue", state="error")
        st.error(f"Erreur technique : {str(e)}")