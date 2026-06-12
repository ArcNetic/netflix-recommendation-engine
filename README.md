# Netflix Recommendation System

This repository contains the source code, data pipelines, and interactive deployment for a personalized recommendation system built using the Netflix Prize Dataset. This project was developed as a submission for the large-scale streaming platform recommendation challenge.

## Project Overview

The objective of this project is to learn user preferences from historical interactions and generate highly personalized content recommendations. 
We implemented and evaluated multiple recommendation architectures to solve this problem, specifically focusing on handling the inherent sparsity of the Netflix dataset.

### Key Features
- **Exploratory Data Analysis:** Comprehensive analysis of rating bias, long-tail movie popularity, user activity, and temporal interaction trends.
- **Matrix Factorization (SVD):** A high-performance latent factor model popularized by the original Netflix Prize.
- **Item-Based Collaborative Filtering:** A highly memory-efficient baseline model using cosine similarity.
- **Weighted Hybrid Model:** An ensemble combining SVD (80%) and Item-Based CF (20%) for superior predictive accuracy and ranking performance.
- **Premium Interactive Dashboard:** A custom Streamlit web application with Netflix-style aesthetics for exploring user histories and generating dynamic Top-10 recommendations.

## Evaluation Metrics

The models were evaluated using the following mandatory metrics:
1. **RMSE (Root Mean Squared Error):** Measuring rating prediction accuracy.
2. **MAP@10 (Mean Average Precision @ 10):** Measuring ranking quality (Relevance threshold $\ge$ 3.5 stars).

| Model | RMSE | MAP@10 |
| :--- | :--- | :--- |
| **Item-Based CF (Baseline)** | 0.9909 | 0.7524 |
| **SVD Matrix Factorization** | 0.9002 | 0.7900 |
| **Hybrid Model (Winner)** | **0.8987** | **0.7905** |

---

## Repository Structure

```text
Netflix-Recommendation-System/
│── app/
│   └── main.py                     # Streamlit Interactive Dashboard
│── data/
│   ├── raw/                        # Original Netflix dataset files (combined_data_1.txt, movie_titles.csv)
│   └── processed/                  # Memory-optimized dataset (.pkl)
│── models/                         # Serialized SVD and KNN models (.pkl)
│── notebooks/
│   ├── 01_data_loading.ipynb       # Data parsing, cleaning, EDA, and memory optimization
│   └── 02_recommendation_models.ipynb # Model training, evaluation, and MAP@10 computation
│── results/
│   └── evaluation_metrics.json     # Automatically tracked metrics
│── src/
│   └── find_cases.py               # Script used to identify qualitative Success/Failure cases
│── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## How to Reproduce the Results

### 1. Environment Setup
Ensure you have Python 3.9+ installed. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/Scripts/activate      # On Windows PowerShell
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Download Data
Download the [Kaggle Netflix Prize Dataset](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data).
Place `combined_data_1.txt` and `movie_titles.csv` inside the `data/raw/` directory.

### 3. Run the Pipelines
Execute the Jupyter notebooks in order to reproduce the data cleaning, EDA, and model training processes:
1. Run `notebooks/01_data_loading.ipynb` to generate `data/processed/cleaned_data_1.pkl`.
2. Run `notebooks/02_recommendation_models.ipynb` to train the models, compute metrics, and export the `.pkl` files to `models/`.

### 4. Launch the Interactive Dashboard
To explore the recommendations visually and analyze specific user case studies, launch the Streamlit app:
```bash
streamlit run app/main.py
```
This will open the Netflix-themed dashboard in your web browser.

---

## Qualitative Case Studies

Our analysis highlighted the model's strengths and the inherent challenges of recommendation systems:
- **Latent Feature Discovery (Success):** The SVD algorithm successfully mapped niche users with highly eclectic tastes (e.g., historical dramas and sci-fi) to relevant, highly-acclaimed titles (*The West Wing*, *Pride and Prejudice*) without resorting to simple genre-matching.
- **The Cold Start Problem (Failure):** For users with extreme data sparsity (e.g., exactly 1 rating), the Hybrid model defaults to popularity bias, recommending global hits (*Lost*) rather than personalized content. This highlights the necessity for future content-based fallback strategies.
