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

## Run the website

The site is plain HTML, CSS and JavaScript, with no build step. It needs a local server because browsers block data files on pages opened directly from disk:

```
python -m http.server 8000
```

Then open <http://localhost:8000>.

## Run the Python version

```
pip install -r requirements.txt
python recommender.py     # interactive command-line recommender
python evaluate.py        # compares the methods and tests the network
python generate_data.py   # rebuilds movies_data.json and model.json
```

Run `generate_data.py` again after changing `movies.csv` or the model, so that the website matches.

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

## Results

Measured on 951 held-out films:

| Network | Accuracy | Precision | Recall |
|---|---|---|---|
| With rating as an input | 99.3% | 100.0% | 88.7% |
| Without rating | 94.7% | 80.0% | 25.8% |
| Always guessing "not a hit" | 93.5% | – | 0.0% |

The "hit" label comes from the rating itself, so the first network mostly relearns the 7.5 cut-off. The second is the fairer test, and it beats guessing only slightly.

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
