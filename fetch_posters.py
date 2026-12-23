"""
fetch_posters.py
Finds a poster for each film and saves the image links to posters.json.
Free, with no account or key: Wikidata matches each TMDB id to its English
Wikipedia article, and Wikipedia gives that article's main image.
Takes a few minutes, because Wikipedia limits how fast it can be asked.
Safe to stop and run again: films already looked up are skipped.
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

WIKIDATA = "https://query.wikidata.org/sparql"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "CineAI-student-project/1.0", "Accept": "application/json"}
OUTPUT = "posters.json"
PAUSE = 2   # seconds between Wikipedia requests


def post(url, params):
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, data=data, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if attempt == 4 or (error.code != 429 and error.code < 500):
                raise
            time.sleep(int(error.headers.get("Retry-After") or 0) or 10 * 2 ** attempt)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def find_articles(movie_ids):
    """Return {TMDB id: Wikipedia article title}."""
    articles = {}
    for batch in chunks(movie_ids, 400):
        ids = " ".join(f'"{i}"' for i in batch)
        # P4947 is Wikidata's "TMDB movie ID" property
        query = f"""SELECT ?id ?title WHERE {{
            hint:Query hint:optimizer "None".
            VALUES ?id {{ {ids} }}
            ?film wdt:P4947 ?id.
            ?page schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title.
        }}"""
        for row in post(WIKIDATA, {"query": query, "format": "json"})["results"]["bindings"]:
            articles[row["id"]["value"]] = row["title"]["value"]
        print(f"Articles found: {len(articles)}", flush=True)
    return articles


def find_images(titles):
    """Return {article title: image link} for up to 50 articles."""
    query = post(WIKIPEDIA, {
        "action": "query", "format": "json", "formatversion": 2,
        "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 330,
        "pilicense": "any", "pilimit": 50, "redirects": 1,
        "titles": "|".join(titles),
    })["query"]
    renamed = {r["to"]: r["from"] for key in ("normalized", "redirects") for r in query.get(key, [])}
    images = {}
    for page in query["pages"]:
        thumb = page.get("thumbnail")
        # Posters are portrait: skip logos, stills and other wide images
        if thumb and thumb["width"] < 0.85 * thumb["height"]:
            images[renamed.get(page["title"], page["title"])] = thumb["source"].split("?")[0]
    return images


def main():
    with open("movies_data.json", encoding="utf-8") as f:
        movies = json.load(f)
    posters = {}
    if os.path.exists(OUTPUT):
        with open(OUTPUT, encoding="utf-8") as f:
            posters = json.load(f)

    # Most voted first, so the best known films are covered early
    movies.sort(key=lambda m: -m["votes"])
    todo = [str(m["id"]) for m in movies if str(m["id"]) not in posters]
    articles = find_articles(todo)

    for n, batch in enumerate(chunks(todo, 50), 1):
        titles = sorted({articles[i] for i in batch if i in articles})
        images = find_images(titles) if titles else {}
        for i in batch:
            posters[i] = images.get(articles.get(i), "")   # "" means no poster found
        with open(OUTPUT, "w", encoding="utf-8") as f:
            json.dump(posters, f, ensure_ascii=False, separators=(",", ":"))
        print(f"{min(n * 50, len(todo))} of {len(todo)} films checked", flush=True)
        time.sleep(PAUSE)

    print(f"Done: {sum(map(bool, posters.values()))} posters for {len(movies)} films.")


if __name__ == "__main__":
    main()
