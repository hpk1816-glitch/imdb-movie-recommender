# 🎬 IMDb Movie Recommendation System Using Storylines

A content-based movie recommendation system that scrapes 2024 IMDb movies, processes their storylines using NLP, and recommends similar movies through an interactive Streamlit web app.

---

## 📌 Project Overview

| | |
|---|---|
| **Domain** | Entertainment / Data Analytics / Recommender Systems |
| **Tech Stack** | Python, Selenium, NLTK, Scikit-learn, Streamlit, Pandas |
| **Algorithm** | TF-IDF Vectorization + Cosine Similarity |

---

## 🗂️ Project Structure

```
├── imdb_scraper.py     # Selenium scraper – collects movie names & storylines
├── recommender.py      # NLP engine – TF-IDF model + cosine similarity
├── app.py              # Streamlit web application
├── requirements.txt    # Python dependencies
├── imdb_movies_2024.csv  # (Generated after scraping)
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/imdb-movie-recommender.git
cd imdb-movie-recommender
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install ChromeDriver
Make sure **Google Chrome** is installed. ChromeDriver is managed automatically via `webdriver-manager`.

---

## 🚀 Running the Project

### Step 1 – Scrape IMDb data
```bash
python imdb_scraper.py
```
This creates `imdb_movies_2024.csv` with columns `movie_name` and `storyline`.

### Step 2 – Test the recommendation engine (optional)
```bash
python recommender.py imdb_movies_2024.csv
```

### Step 3 – Launch the Streamlit app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔄 Workflow

```
IMDb Website (2024 Movies)
        │
        ▼  Selenium
  imdb_scraper.py   ──►  imdb_movies_2024.csv
        │
        ▼  NLTK (clean, tokenize, lemmatize)
  recommender.py    ──►  TF-IDF Matrix
        │
        ▼  Cosine Similarity
    app.py (Streamlit)  ──►  Top-N Recommendations
```

---

## 💡 How It Works

1. **Scraping** – Selenium navigates IMDb's 2024 movie search page and visits each film's detail page to extract the plot summary.
2. **Text Cleaning** – Storylines are lower-cased, stripped of punctuation and stop words, then lemmatized using NLTK.
3. **Vectorization** – `TfidfVectorizer` (with bigrams) converts cleaned text into numerical vectors.
4. **Similarity** – Cosine similarity is computed between the user's input vector and all movie vectors.
5. **Output** – The top-N most similar movies are displayed with their names, storylines, and similarity scores.

---

## 📊 Features

- ✅ Scrape up to 200 IMDb 2024 movies automatically
- ✅ NLP preprocessing pipeline (stop word removal, lemmatization)
- ✅ TF-IDF + Cosine Similarity recommendation engine
- ✅ Interactive Streamlit UI with custom or existing movie input
- ✅ Dataset analytics dashboard (word count distribution, top TF-IDF terms)
- ✅ Download recommendations as CSV

---

## 📋 Coding Standards

This project follows [PEP 8](https://www.python.org/dev/peps/pep-0008/) Python coding conventions.

---

## 📄 License

MIT License – feel free to use and modify.
