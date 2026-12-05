"""Shared paths and helpers for the Chess Cheating Detection pipeline."""
import hashlib, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_raw", "lichess_db_standard_rated_2013-01.pgn.zst")
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
STOCKFISH = os.environ.get("STOCKFISH_PATH",
                           os.path.join(ROOT, "engine", "stockfish", "stockfish-windows-x86-64-universal.exe"))
for d in (DATA, RESULTS):
    os.makedirs(d, exist_ok=True)

SALT = "ccd-2026"  # fixed salt: stable pseudonyms across runs; usernames are never written to disk


def pseudonym(username: str) -> str:
    """One-way pseudonym for a Lichess username (players are never identified in outputs)."""
    return "P" + hashlib.sha256((SALT + username.lower()).encode()).hexdigest()[:10]


def save_json(name, obj):
    with open(os.path.join(RESULTS, name), "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, default=str)
