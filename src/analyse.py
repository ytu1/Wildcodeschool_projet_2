#%% [markdown]
# # 🎬 Analyse et Nettoyage des Données - Ciné Creuse
# Ce script remplace le notebook Jupyter. Il nettoie les données brutes IMDb
# et génère les graphiques pour le rapport client.

#%% 1. IMPORTS ET CONFIGURATION
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Configuration esthétique des graphiques
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# --- GESTION INTELLIGENTE DES CHEMINS ---
# Cela permet de trouver les fichiers peu importe d'où on lance le script
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # Le dossier où est ce fichier
# On remonte d'un cran si le fichier est dans 'src', sinon on ajuste
PROJECT_ROOT = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == 'src' else BASE_DIR

RAW_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'raw', 'data.tsv')
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'movies_main.csv')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'reports', 'figures')

# Création des dossiers de sortie s'ils n'existent pas
os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

print(f"📂 Répertoire du projet détecté : {PROJECT_ROOT}")

#%% 2. CHARGEMENT DES DONNÉES
print("⏳ Chargement des données brutes en cours...")

try:
    # On charge le fichier (séparateur tabulation pour les .tsv IMDb)
    # low_memory=False évite les avertissements sur les gros fichiers
    df = pd.read_csv(RAW_DATA_PATH, sep='\t', low_memory=False)
    print(f"✅ Chargement réussi ! {df.shape[0]} lignes chargées.")
except FileNotFoundError:
    print(f"❌ ERREUR : Le fichier est introuvable ici : {RAW_DATA_PATH}")
    print("Assurez-vous d'avoir téléchargé 'title.basics.tsv' et de l'avoir renommé 'data.tsv' dans data/raw/")
    exit()

#%% 3. NETTOYAGE DES DONNÉES (Data Cleaning)
print("🧹 Début du nettoyage...")

# A. Remplacer les '\N' (null chez IMDb) par de vraies valeurs manquantes
df = df.replace('\\N', np.nan)

# B. Conversion des colonnes en numérique
cols_numeriques = ['startYear', 'runtimeMinutes', 'averageRating', 'numVotes']
for col in cols_numeriques:
    # errors='coerce' transforme les erreurs (texte) en NaN
    df[col] = pd.to_numeric(df[col], errors='coerce')

# C. Filtrage (La stratégie métier)
# 1. On garde uniquement les films (pas les séries, etc, si le type existe)
if 'titleType' in df.columns:
    df_clean = df[df['titleType'] == 'movie'].copy()
else:
    df_clean = df.copy()

# 2. Films après 1950
df_clean = df_clean[df_clean['startYear'] >= 1950]

# 3. Films de plus de 45 minutes (Longs métrages)
df_clean = df_clean[df_clean['runtimeMinutes'] > 45]

# 4. Films avec au moins 200 votes (Pour la fiabilité)
df_clean = df_clean[df_clean['numVotes'] >= 200]

# 5. Suppression des lignes vides critiques
df_clean = df_clean.dropna(subset=['primaryTitle', 'genres', 'averageRating'])

print(f"✨ Nettoyage terminé. Il reste {df_clean.shape[0]} films qualifiés.")

#%% 4. EXPLORATION ET VISUALISATION (Data Viz)
print("📊 Génération des graphiques...")

# GRAPHIQUE 1 : Distribution des notes
plt.figure(figsize=(10, 5))
sns.histplot(df_clean['averageRating'], bins=30, kde=True, color='#ff4b4b')
plt.title("Distribution des notes IMDb (Films > 1950)")
plt.xlabel("Note sur 10")
plt.ylabel("Nombre de films")
# Sauvegarde
path_img1 = os.path.join(FIGURES_DIR, 'dist_notes.png')
plt.savefig(path_img1)
print(f"   -> Graphique 1 sauvegardé : {path_img1}")
plt.show() # Affiche une fenêtre pop-up (fermez-la pour continuer le script)

# GRAPHIQUE 2 : Top 10 Genres
# Séparation des genres (ex: "Action,Comedy" -> "Action", "Comedy")
genres_series = df_clean['genres'].str.split(',', expand=True).stack().reset_index(level=1, drop=True)
top_genres = genres_series.value_counts().head(10)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_genres.values, y=top_genres.index, hue=top_genres.index, palette="viridis", legend=False)
plt.title("Top 10 des Genres les plus fréquents")
plt.xlabel("Nombre de films")
# Sauvegarde
path_img2 = os.path.join(FIGURES_DIR, 'top_genres.png')
plt.savefig(path_img2)
print(f"   -> Graphique 2 sauvegardé : {path_img2}")
plt.show()

#%% 5. EXPORTATION FINALE
print("💾 Sauvegarde du fichier propre...")

# On ne garde que les colonnes utiles pour l'App
cols_utiles = ['tconst', 'primaryTitle', 'startYear', 'runtimeMinutes', 'genres', 'averageRating', 'numVotes']

# Sauvegarde
df_clean[cols_utiles].to_csv(PROCESSED_DATA_PATH, index=False)

print(f"✅ SUCCÈS ! Fichier généré : {PROCESSED_DATA_PATH}")
print("🚀 Vous pouvez maintenant lancer l'application Streamlit.")