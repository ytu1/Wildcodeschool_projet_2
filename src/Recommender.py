import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import os

# --- 1. CHARGEMENT DES DONNÉES ---
current_dir = os.path.dirname(os.path.abspath(__file__))
# On va chercher le fichier propre que tu as créé
file_path = os.path.join(current_dir, '..', 'data', 'processed', 'movies_main.csv')

print("Chargement des films...")
df = pd.read_csv(file_path)
print(f"Films chargés : {len(df)}")

# --- 2. PRÉPARATION DES DONNÉES (Feature Engineering) ---
# L'ordinateur a besoin de chiffres. 
# On va transformer les genres (ex: "Action,Adventure") en colonnes (1 ou 0).

print("Transformation des genres en chiffres...")
# On sépare les genres par la virgule
df['genres_list'] = df['genres'].str.split(',')

# On utilise une astuce Pandas pour faire le One-Hot Encoding
# Chaque genre devient une colonne (Genre_Action, Genre_Comedy...)
df_genres = df['genres'].str.get_dummies(sep=',')

print(f" -> {df_genres.shape[1]} genres uniques identifiés.")

# On colle ces nouvelles colonnes à notre tableau principal
# On ajoute aussi l'année et la durée comme critères
X = pd.concat([df_genres, df[['startYear', 'runtimeMinutes', 'averageRating']]], axis=1)

# Petit nettoyage : Si une valeur manque (NaN), on la remplace par 0
X = X.fillna(0)

# --- 3. ENTRAÎNEMENT DU MODÈLE (Machine Learning) ---
print("Entraînement de l'IA (KNN)...")

# On utilise l'algo des "Voisins les plus proches"
# n_neighbors=21 : On cherchera les 20 films les plus proches (+ le film lui-même)
model_knn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=21)
model_knn.fit(X)

print("✅ Modèle entraîné avec succès !")

# --- 4. TEST DU MODÈLE ---
# Essayons de trouver un film pour voir si ça marche
film_a_chercher = "Titanic"

# On cherche le film dans la base (insensible à la casse)
film_trouve = df[df['primaryTitle'].str.contains(film_a_chercher, case=False, na=False)]

if not film_trouve.empty:
    # On prend le premier résultat trouvé
    idx_film = film_trouve.index[0]
    titre_complet = df.iloc[idx_film]['primaryTitle']
    print(f"\n🔎 Film trouvé : {titre_complet}")

    # L'IA calcule les voisins
    distances, indices = model_knn.kneighbors([X.iloc[idx_film]])

    print(f"\n🎬 Recommandations pour '{titre_complet}' :")
    # On affiche les résultats (on saute le premier car c'est le film lui-même)
    for i in range(1, len(indices[0])):
        idx_voisin = indices[0][i]
        titre_voisin = df.iloc[idx_voisin]['primaryTitle']
        annee = df.iloc[idx_voisin]['startYear']
        print(f"   {i}. {titre_voisin} ({int(annee)})")
else:
    print(f" Le film '{film_a_chercher}' n'est pas dans la base.")