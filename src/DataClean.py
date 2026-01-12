import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration pour que les graphiques soient jolis
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# --- 1. CONFIGURATION DES CHEMINS ---
# Permet de trouver les dossiers peu importe qui lance le script (Toi ou tes collègues)
current_dir = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(current_dir, '..', 'data', 'raw')
PROCESSED_PATH = os.path.join(current_dir, '..', 'data', 'processed')

# Création du dossier de sortie s'il n'existe pas
os.makedirs(PROCESSED_PATH, exist_ok=True)

print("=== DÉMARRAGE DU NETTOYAGE ===")

# --- 2. FILTRAGE PAR LES NOTES (title.ratings) ---
print("[1/4] Chargement et filtrage des notes (Ratings)...")
ratings_path = os.path.join(RAW_PATH, "title.ratings.tsv.gz")

# On charge les notes
df_ratings = pd.read_csv(
    ratings_path, 
    sep='\t', 
    na_values='\\N',
    dtype={'tconst': 'str', 'averageRating': 'float32', 'numVotes': 'int32'}
)

# FILTRE : On garde les films avec au moins 1000 votes (Gage de qualité/popularité)
SEUIL_VOTES = 1000
df_ratings = df_ratings[df_ratings['numVotes'] >= SEUIL_VOTES]
valid_tconsts = set(df_ratings['tconst']) # Set de référence pour les ID valides

print(f"   -> Films conservés après filtre votes : {len(df_ratings)}")


# --- 3. RÉCUPÉRATION DES INFOS FILMS (title.basics) ---
print("[2/4] Chargement des infos films (Basics) avec FILTRAGE MARCHÉ...")
basics_path = os.path.join(RAW_PATH, "title.basics.tsv.gz")
chunks = []

for chunk in pd.read_csv(basics_path, sep='\t', na_values='\\N', chunksize=1000000):
    
    # --- FILTRE 1 : C'est un film (Technique) ---
    mask_type = chunk['titleType'] == 'movie'
    
    # --- FILTRE 2 : Pertinence (Votes > 1000) ---
    mask_votes = chunk['tconst'].isin(valid_tconsts)
    
    # --- FILTRE 3 : Pas de contenu Adulte (Business / Éthique) ---
    # La colonne isAdult vaut 1 si c'est du porno, 0 sinon.
    mask_adult = chunk['isAdult'] == 0
    
    # --- FILTRE 4 : Période temporelle (Marché Creuse) ---
    # On convertit l'année pour pouvoir comparer
    # On garde, par exemple, à partir de 1950 car ta cible a grandi avec ces films.
    # Note : On traite les erreurs (NaN) en mettant une année par défaut ou en ignorant
    chunk['startYear'] = pd.to_numeric(chunk['startYear'], errors='coerce')
    mask_year = chunk['startYear'] >= 1950
    
    # APPLICATION DE TOUS LES FILTRES EN MÊME TEMPS
    clean_chunk = chunk[mask_type & mask_votes & mask_adult & mask_year].copy()
    
    chunks.append(clean_chunk)

df_basics = pd.concat(chunks)

# Fusion immédiate Basics + Ratings
df_main = pd.merge(df_basics, df_ratings, on='tconst')

# Nettoyage des colonnes inutiles pour alléger
cols_to_keep = ['tconst', 'primaryTitle', 'startYear', 'runtimeMinutes', 'genres', 'averageRating', 'numVotes']
df_main = df_main[cols_to_keep]

# Conversion des types pour éviter les bugs graphiques
df_main['startYear'] = pd.to_numeric(df_main['startYear'], errors='coerce')
df_main['runtimeMinutes'] = pd.to_numeric(df_main['runtimeMinutes'], errors='coerce')
df_main = df_main.dropna(subset=['startYear', 'genres']) # On supprime si pas d'année ou pas de genre

print(f"   -> Base principale consolidée : {len(df_main)} films.")


# --- 4. AJOUT DES RÉALISATEURS (title.crew) ---
print("[3/4] Ajout des réalisateurs (Crew)...")
crew_path = os.path.join(RAW_PATH, "title.crew.tsv.gz")

# On lit juste les colonnes tconst et directors
df_crew = pd.read_csv(crew_path, sep='\t', na_values='\\N', usecols=['tconst', 'directors'])
df_main = pd.merge(df_main, df_crew, on='tconst', how='left')


# --- 5. ANALYSE DES ACTEURS (title.principals + name.basics) ---
# NOTE : On ne fusionne pas tout dans df_main car ça ferait exploser le fichier.
# On va créer un fichier séparé "actors_stats.csv" juste pour les graphiques.
print("[4/4] Analyse des acteurs (Principals)...")
principals_path = os.path.join(RAW_PATH, "title.principals.tsv.gz")
names_path = os.path.join(RAW_PATH, "name.basics.tsv.gz")

actor_counts = {} # Dictionnaire pour compter les acteurs

# On scanne les castings des films sélectionnés uniquement
for chunk in pd.read_csv(principals_path, sep='\t', na_values='\\N', chunksize=1000000):
    # On garde : liens avec nos films ET categorie acteur/actrice
    mask_movie = chunk['tconst'].isin(valid_tconsts)
    mask_role = chunk['category'].isin(['actor', 'actress'])
    
    filtered = chunk[mask_movie & mask_role]
    
    # On compte les apparitions des nconst (ID des acteurs)
    if not filtered.empty:
        counts = filtered['nconst'].value_counts()
        for nconst, count in counts.items():
            actor_counts[nconst] = actor_counts.get(nconst, 0) + count

# On transforme le dico en DataFrame
df_actors_ids = pd.DataFrame(list(actor_counts.items()), columns=['nconst', 'count'])
df_actors_ids = df_actors_ids.sort_values('count', ascending=False).head(1000) # On garde le TOP 1000

# On va chercher les vrais noms dans name.basics
df_names = pd.read_csv(names_path, sep='\t', na_values='\\N', usecols=['nconst', 'primaryName'])
df_top_actors = pd.merge(df_actors_ids, df_names, on='nconst')


# --- SAUVEGARDE FINALE ---
print("Sauvegarde des fichiers...")
file_main = os.path.join(PROCESSED_PATH, 'movies_main.csv')
file_actors = os.path.join(PROCESSED_PATH, 'top_actors.csv')

df_main.to_csv(file_main, index=False)
df_top_actors.to_csv(file_actors, index=False)

print(f"SUCCÈS ! Fichiers générés dans {PROCESSED_PATH}")