import pandas as pd
import surprise
import os

print("Loading data and models...")
df = pd.read_pickle("../data/processed/cleaned_data_1.pkl")
movies = pd.read_csv("../data/raw/movie_titles.csv", encoding="latin1", header=None, names=["movie_id", "year", "title"], on_bad_lines="skip")
_, model_svd = surprise.dump.load("../models/model_svd.pkl")
_, model_knn = surprise.dump.load("../models/model_knn.pkl")

# Helper to get recommendations for a user
def get_recs(uid):
    user_history = df[df['user_id'] == uid]
    watched_movies = set(user_history['movie_id'])
    all_movies = set(movies['movie_id'])
    unwatched = list(all_movies - watched_movies)
    
    predictions = []
    for m_id in unwatched:
        svd_est = model_svd.predict(uid, m_id).est
        knn_est = model_knn.predict(uid, m_id).est
        hybrid_score = (0.8 * svd_est) + (0.2 * knn_est)
        predictions.append((m_id, hybrid_score))
        
    predictions.sort(key=lambda x: x[1], reverse=True)
    return user_history, predictions[:10]

print("\n--- Searching for a Success Case (User with clear niche) ---")
# Find movies with "Lord of the Rings" or "Star Trek"
niche_movies = movies[movies['title'].str.contains("Star Trek", na=False)]
print("Niche movies found:", niche_movies.head(3))
if len(niche_movies) > 0:
    m_id_target = niche_movies.iloc[0]['movie_id']
    # Find users who rated this highly
    niche_users = df[(df['movie_id'] == m_id_target) & (df['rating'] >= 4)]['user_id'].value_counts()
    if len(niche_users) > 0:
        uid_success = niche_users.index[0] # Pick most active user among those
        history, recs = get_recs(uid_success)
        print(f"\nSUCCESS CASE - User {uid_success}")
        print("History (Highly Rated):")
        high = history[history['rating'] >= 4]
        for _, row in high.head(10).iterrows():
            print(f"- {row['title']} ({row['rating']})")
            
        print("\nTop 5 Recommendations:")
        for m_id, score in recs[:5]:
            title = movies[movies['movie_id'] == m_id]['title'].values[0]
            print(f"- {title} (Score: {score:.2f})")

print("\n--- Searching for a Failure Case (Cold Start / Sparsity) ---")
# Find a user with exactly 1 or 2 ratings
user_counts = df['user_id'].value_counts()
sparse_users = user_counts[user_counts == 1].index
if len(sparse_users) > 0:
    uid_fail = sparse_users[0]
    history, recs = get_recs(uid_fail)
    print(f"\nFAILURE CASE (Cold Start) - User {uid_fail}")
    print("History:")
    hist = history
    for _, row in hist.iterrows():
        print(f"- {row['title']} ({row['rating']})")
        
    print("\nTop 5 Recommendations:")
    for m_id, score in recs[:5]:
        title = movies[movies['movie_id'] == m_id]['title'].values[0]
        print(f"- {title} (Score: {score:.2f})")
