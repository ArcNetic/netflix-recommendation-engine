import streamlit as st
import pandas as pd
import surprise
import os

st.set_page_config(page_title="Netflix Recommender", page_icon="🍿", layout="wide")

# Inject Custom CSS for Netflix-style Aesthetics
st.markdown("""
    <style>
    /* Global styles */
    .stApp {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #E50914 !important;
        font-weight: bold;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #E50914;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #f40612;
        box-shadow: 0 0 15px rgba(229, 9, 20, 0.5);
        color: white;
    }
    
    /* Movie Cards */
    .movie-card {
        background: #2f2f2f;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        transition: transform 0.2s;
        border-left: 5px solid #E50914;
    }
    .movie-card:hover {
        transform: scale(1.02);
    }
    .movie-title {
        font-size: 1.1em;
        font-weight: bold;
        color: #ffffff;
    }
    .movie-year {
        color: #aaaaaa;
        font-size: 0.9em;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🍿 Netflix Recommendation Engine")
st.markdown("Discover your next favorite movie, powered by a Hybrid AI Model (SVD + Item-Based CF).")

# Data Loading
@st.cache_resource
def load_data():
    try:
        df = pd.read_pickle("data/processed/cleaned_data_1.pkl")
        movies = pd.read_csv("data/raw/movie_titles.csv", encoding="latin1", header=None, names=["movie_id", "year", "title"], on_bad_lines="skip")
        return df, movies
    except Exception as e:
        return None, None

@st.cache_resource
def load_models():
    try:
        _, svd = surprise.dump.load("models/model_svd.pkl")
        _, knn = surprise.dump.load("models/model_knn.pkl")
        return svd, knn
    except Exception as e:
        return None, None

df, movies = load_data()
model_svd, model_knn = load_models()

if df is None or model_svd is None:
    st.error("Data or models not found. Please ensure you have run the Notebooks and saved the models!")
    st.stop()

# Build movie lookup dictionary
movie_dict = dict(zip(movies['movie_id'], zip(movies['title'], movies['year'])))

# Sidebar
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg", width=150)
st.sidebar.markdown("---")
st.sidebar.header("User Dashboard")

# Get a sample list of users to select from (top 100 most active for demo)
top_users = df['user_id'].value_counts().head(100).index.tolist()

# Ensure our specific Case Study users from the presentation are at the top of the list!
case_study_users = [1907667, 1989766]
for u in case_study_users:
    if u not in top_users:
        top_users.insert(0, u)

selected_user = st.sidebar.selectbox("Select a User ID:", [None] + top_users)

if not selected_user:
    st.info("👈 Please select a User ID from the sidebar to generate personalized recommendations.")
    st.stop()

# Main Application
user_history = df[df['user_id'] == selected_user]
high_ratings = user_history[user_history['rating'] >= 4]

st.subheader(f"🎬 User Context: Previous Favorites")
st.markdown(f"User **{selected_user}** has watched {len(user_history)} movies and loved these:")

# Display historical highly rated movies
cols = st.columns(3)
for i, row in high_ratings.head(6).iterrows():
    m_id = row['movie_id']
    title, year = movie_dict.get(m_id, ("Unknown", "N/A"))
    with cols[i % 3]:
        st.markdown(f"""
        <div class="movie-card">
            <div class="movie-title">{title}</div>
            <div class="movie-year">{int(year) if pd.notnull(year) else 'N/A'} • Rated: {row['rating']} ⭐</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.subheader("🔥 Top 10 Recommendations (Hybrid Model)")

if st.button("Generate Recommendations"):
    with st.spinner("Analyzing millions of data points..."):
        # Get all movies the user hasn't rated yet
        watched_movies = set(user_history['movie_id'])
        all_movies = set(movies['movie_id'])
        unwatched = list(all_movies - watched_movies)
        
        predictions = []
        for m_id in unwatched:
            # SVD
            svd_est = model_svd.predict(selected_user, m_id).est
            # KNN
            knn_est = model_knn.predict(selected_user, m_id).est
            
            # Hybrid Calculation
            hybrid_score = (0.8 * svd_est) + (0.2 * knn_est)
            predictions.append((m_id, hybrid_score))
            
        # Sort and get top 10
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_10 = predictions[:10]
        
        st.success("Recommendations successfully generated!")
        
        def get_explanation(recommended_m_id, high_ratings, model_knn, movie_dict):
            try:
                # Convert raw movie id to inner id used by Surprise
                inner_iid = model_knn.trainset.to_inner_iid(recommended_m_id)
                # Get nearest items (neighbors)
                neighbors = model_knn.get_neighbors(inner_iid, k=50)
                neighbor_raw_ids = [model_knn.trainset.to_raw_iid(inner_id) for inner_id in neighbors]
                
                # Check intersection with user's high ratings
                user_liked_ids = set(high_ratings['movie_id'])
                intersection = [m for m in neighbor_raw_ids if m in user_liked_ids]
                
                if intersection:
                    titles = [movie_dict.get(m, ("Unknown", ""))[0] for m in intersection[:2]]
                    if len(titles) == 1:
                        return f"💡 Because you loved: <b>{titles[0]}</b>"
                    else:
                        return f"💡 Because you loved: <b>{titles[0]}</b> and <b>{titles[1]}</b>"
            except Exception:
                pass
            return "💡 Recommended by our Latent SVD Discovery Engine"
        
        # Display recommendations beautifully
        r_cols = st.columns(2)
        for i, (m_id, score) in enumerate(top_10):
            title, year = movie_dict.get(m_id, ("Unknown", "N/A"))
            explanation = get_explanation(m_id, high_ratings, model_knn, movie_dict)
            
            with r_cols[i % 2]:
                st.markdown(f"""
                <div class="movie-card" style="border-left: 5px solid #E50914;">
                    <div class="movie-title">#{i+1}: {title}</div>
                    <div class="movie-year">{int(year) if pd.notnull(year) else 'N/A'} • Match Score: {score:.2f}/5.00</div>
                    <div style="margin-top: 10px; font-size: 0.85em; color: #46d369;">{explanation}</div>
                </div>
                """, unsafe_allow_html=True)
