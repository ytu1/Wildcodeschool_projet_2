import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- 1. CONFIGURATION ---
sns.set_theme(style="whitegrid")
current_dir = os.path.dirname(os.path.abspath(__file__))
# On pointe vers le dossier processed
processed_path = os.path.join(current_dir, '..', 'data', 'processed')
# On crée un dossier pour SAUVEGARDER les images (car on ne les voit pas direct)
output_img_path = os.path.join(current_dir, '..', 'reports', 'figures')
os.makedirs(output_img_path, exist_ok=True)

print("=== DÉMARRAGE DE L'EXPLORATION ===")

# --- 2. CHARGEMENT ---
try:
    df_movies = pd.read_csv(os.path.join(processed_path, 'movies_main.csv'))
    df_actors = pd.read_csv(os.path.join(processed_path, 'top_actors.csv'))
    print(f"Données chargées : {len(df_movies)} films.")
except FileNotFoundError:
    print("ERREUR : Fichiers introuvables. Lance DataClean.py d'abord.")
    exit()

# --- 3. ANALYSE GENRES ---
print("Génération du graphique des Genres...")
df_genres = df_movies.assign(genres=df_movies['genres'].str.split(',')).explode('genres')
genre_counts = df_genres['genres'].value_counts().head(15)

plt.figure(figsize=(12, 8))
sns.barplot(x=genre_counts.values, y=genre_counts.index, palette="viridis")
plt.title("Top 15 Genres")
plt.xlabel("Nombre de films")
# AU LIEU D'AFFICHER, ON SAUVEGARDE
plt.savefig(os.path.join(output_img_path, "1_genres.png"))
plt.close() # Important pour libérer la mémoire
print(f" -> Graphique sauvegardé dans {output_img_path}/1_genres.png")

# --- 4. ANALYSE DURÉE ---
print("Génération du graphique des Durées...")
duration_trend = df_movies.groupby('startYear')['runtimeMinutes'].median()
plt.figure(figsize=(14, 6))
sns.lineplot(x=duration_trend.index, y=duration_trend.values, color='#E50914')
plt.title("Évolution de la durée")
plt.savefig(os.path.join(output_img_path, "2_duree.png"))
plt.close()
print(f" -> Graphique sauvegardé dans {output_img_path}/2_duree.png")

# --- 5. TOP ACTEURS ---
print("Génération du graphique des Acteurs...")
top_stars = df_actors.head(15)
plt.figure(figsize=(12, 8))
sns.barplot(x='count', y='primaryName', data=top_stars, palette="magma")
plt.title("Top 15 Acteurs")
plt.savefig(os.path.join(output_img_path, "3_acteurs.png"))
plt.close()
print(f" -> Graphique sauvegardé dans {output_img_path}/3_acteurs.png")

print("=== EXPLORATION TERMINÉE ===")

# # Petit bonus pour voir les "Meilleurs films" de ta base 
print("\nTOP 5 FILMS PAR NOTE (CRITIQUE + POPULARITÉ)")
top_films = df_movies.sort_values(by=['averageRating', 'numVotes'], ascending=False).head(5)
print(top_films[['primaryTitle', 'startYear', 'genres', 'averageRating', 'numVotes']].to_string(index=False))