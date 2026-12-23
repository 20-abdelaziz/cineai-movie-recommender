# CineAI: Movie Recommender and Watch Planner

Name a film you love and CineAI finds more like it from 4,751 movies, then builds a weekly watch plan. Three AI methods do the work, and the site shows how they compare.

- **Instant results:** recommendations update with every film or filter you choose.
- **Moods:** one tap for a feel-good, scary or family film.
- **Watch plan:** add films, swap them, and copy the plan.
- **Remembers you:** your choices stay in your browser and are not sent anywhere.

Built for **CET251, Introduction to Artificial Intelligence** (Project 13) at El Sewedy University of Technology.

<img src="docs/demo.webp" width="800" alt="Demo: searching for Inception, browsing similar films, choosing Family night and editing the watch plan">

[▶ Download the full-quality video](docs/demo.mp4?raw=true) (MP4, 34 seconds)

## Screenshots

<img src="docs/screenshots/home.jpg" width="800" alt="Home page with a search box and a row of popular film posters">

| Recommendations | Watch plan |
|---|---|
| <img src="docs/screenshots/recommendations.jpg" width="400" alt="Top pick and films similar to Inception"> | <img src="docs/screenshots/watch-plan.jpg" width="400" alt="A film for each day of the week"> |

**On a phone**

<img src="docs/screenshots/mobile-home.jpg" width="220" alt="Home page on a phone"> <img src="docs/screenshots/mobile-recommendations.jpg" width="220" alt="Recommendations on a phone">

## How to run it

You need [Python 3.10 or newer](https://www.python.org/downloads/) and, for the first step, [Git](https://git-scm.com/downloads).

**1. Get the project**

```
git clone https://github.com/20-abdelaziz/cineai-movie-recommender.git
cd cineai-movie-recommender
```

Without Git, choose **Code → Download ZIP** on GitHub, extract it, and open a terminal in that folder.

**2. Start the website**

```
python -m http.server 8000
```

**3. Open it**

Go to <http://localhost:8000> in your browser. Press `Ctrl+C` in the terminal to stop the site.

The website needs nothing else installed. Opening `index.html` directly won't work, because browsers block the data files.

### Run the Python version (optional)

Install the libraries once:

```
pip install -r requirements.txt
```

Then run any of these:

| Command | What it does |
|---|---|
| `python recommender.py` | Asks what you like and recommends films in the terminal |
| `python evaluate.py` | Compares the methods and tests the network |
| `python generate_data.py` | Rebuilds the website's data after you change `movies.csv` or the model |

## Movie posters

Poster images load from Wikipedia, so they need an internet connection. The links are already saved in `posters.json`. To rebuild them, delete that file and run this (free, no account or key):

```
python fetch_posters.py
```

Films without a poster show a coloured title card instead. Posters belong to their respective copyright holders and are shown here for a non-commercial student project.

## How it works

| Method | What it does | Needs liked films | Uses your filters |
|---|---|---|---|
| Cosine similarity | Averages the films you like and finds the closest ones by genre, rating, runtime, popularity and year | Yes | On the website only, with the same 50-vote minimum |
| Rule-based | Keeps films that meet every filter and have at least 50 votes, then sorts by rating | No | Yes |
| Neural network | Estimates whether a film is a hit (rated 7.5 or higher) | No | No |

The network is a scikit-learn `MLPClassifier` with hidden layers of 16 and 8 neurons. `generate_data.py` exports its trained weights, and the website runs the same network in the browser.

## Limitations

- "Will like" is simulated from public ratings. The network does not learn an individual user's taste.
- Each film is represented by its first listed genre only.
- "Family friendly" means that first genre is Animation or Family. It is not an age rating, so check a film before watching with children.

## Files

| File | Purpose |
|---|---|
| `index.html`, `style.css`, `app.js` | The website |
| `movies_data.json`, `model.json` | Data and network weights used by the website |
| `recommender.py` | The three methods and the command-line app |
| `evaluate.py` | Method comparison and network test |
| `generate_data.py` | Builds the website's JSON files |
| `fetch_posters.py`, `posters.json` | Finds poster images on Wikipedia, and the saved image links |
| `movies.csv` | TMDB 5000 Movie Dataset |
| `docs/` | Screenshots and demo video |

## Data

Movie data comes from the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), and poster images come from Wikipedia. This product uses TMDB data but is not endorsed or certified by TMDB.
