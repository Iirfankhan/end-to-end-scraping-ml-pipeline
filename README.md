# End-to-End Web Scraping, EDA & ML Pipeline

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A two-part data science project covering API and HTML scraping, exploratory data analysis, and supervised classification.

A two-part data science project covering API and HTML scraping, exploratory data analysis, and supervised classification.

## Part A: Steam Game Reviews & Sentiment Analysis
- **Data Collection:** Scraped 1,000 English reviews for *EA SPORTS FC 27* (App ID: `4080220`) via the Steam Store Reviews API with cursor pagination and deduplication (`reviews_raw.csv`).
- **EDA:** Cleaned text data (678 reviews retained), analyzed class distribution (`39.5%` positive vs. `60.5%` negative), review lengths, top keywords, playtime distributions, and monthly trends.
- **Modeling:** Trained a `TfidfVectorizer` + `MultinomialNB` classifier achieving **80.1% accuracy** (beating the 60.3% majority-class baseline), comparing standard vs. balanced priors (`[0.5, 0.5]`).

## Part B: NHL Hockey Team Stats & Season Outcome Classification
- **Data Collection:** Scraped all 582 team-season records across 6 pages (`hockey_teams.csv`).
- **EDA:** Handled missing pre-1999 overtime loss records, analyzed historical scoring trends, team win rates, and feature correlations (`goal_diff` $r = 0.887$).
- **Modeling:** Compared a Decision Tree (`max_depth=3`, **75.3% accuracy**, F1 `0.695`) against a Linear SVM with `StandardScaler` (**84.9% accuracy**, F1 `0.820`), visualizing decision boundaries and hyperparameter overfitting behavior.

## Tech Stack
- Python, `requests`, `BeautifulSoup`, `pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `scikit-learn`