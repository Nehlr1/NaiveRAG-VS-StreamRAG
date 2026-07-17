"""One-time corpus fetch. Output .txt files are committed so a clean checkout needs no network.
Text: Wikipedia, CC BY-SA 4.0 (attribution in README)."""
import json
import pathlib
import urllib.parse
import urllib.request

ARTICLES = [
    "Mercury (planet)", "Venus", "Earth", "Mars", "Jupiter",
    "Saturn", "Uranus", "Neptune", "Sun", "Moon",
]
MAX_CHARS = 20_000  # lead + early sections; keeps corpus small and embedding fast
OUT = pathlib.Path(__file__).parent

for title in ARTICLES:
    params = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "format": "json", "titles": title, "redirects": 1,
    })
    req = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{params}",
        headers={"User-Agent": "rag-race-assessment/0.1 (take-home)"},
    )
    with urllib.request.urlopen(req) as r:
        pages = json.load(r)["query"]["pages"]
    text = next(iter(pages.values()))["extract"][:MAX_CHARS]
    name = title.split(" (")[0].lower()
    (OUT / f"{name}.txt").write_text(text)
    print(f"{name}.txt: {len(text)} chars")
