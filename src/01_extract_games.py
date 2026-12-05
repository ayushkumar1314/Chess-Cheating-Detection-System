"""Step 1 - data collection: stream the Lichess Jan-2013 PGN dump (CC0) and keep a clean sample of games.

Selection: rated standard games, base time >= 5 min (blitz/rapid/classical are analysable; bullet is noisy),
both players rated >= 1500, at least 40 plies, normal termination. Usernames are replaced by pseudonyms.
"""
import io, sys, json, random
import zstandard, chess.pgn
from common import RAW, DATA, pseudonym

N_GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 800
random.seed(7)

def base_seconds(tc):
    try:
        return int(tc.split("+")[0])
    except Exception:
        return 0

kept, seen, reasons = [], 0, {}
with open(RAW, "rb") as fh:
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="replace")
    while True:
        game = chess.pgn.read_game(text)
        if game is None:
            break
        seen += 1
        h = game.headers
        def skip(r):
            reasons[r] = reasons.get(r, 0) + 1
        if "Rated" not in h.get("Event", ""):
            skip("unrated"); continue
        if base_seconds(h.get("TimeControl", "-")) < 300:
            skip("fast_time_control"); continue
        try:
            we, be = int(h.get("WhiteElo", "0")), int(h.get("BlackElo", "0"))
        except ValueError:
            skip("no_rating"); continue
        if min(we, be) < 1500:
            skip("rating<1500"); continue
        if h.get("Termination") != "Normal":
            skip("abnormal_termination"); continue
        moves = [m.uci() for m in game.mainline_moves()]
        if len(moves) < 40:
            skip("short_game"); continue
        kept.append({"game_id": h.get("Site", "").rsplit("/", 1)[-1], "white": pseudonym(h["White"]), "black": pseudonym(h["Black"]),
                     "white_elo": we, "black_elo": be, "result": h.get("Result"), "time_control": h.get("TimeControl"),
                     "eco": h.get("ECO"), "opening": h.get("Opening"), "played_at": f"{h.get('UTCDate')} {h.get('UTCTime')}",
                     "moves": moves})

random.shuffle(kept)
sample = kept[:N_GAMES]
with open(f"{DATA}/games.jsonl", "w", encoding="utf8") as f:
    for g in sample:
        f.write(json.dumps(g) + "\n")
players = {g["white"] for g in sample} | {g["black"] for g in sample}
print(f"scanned {seen} games, eligible {len(kept)}, sampled {len(sample)}, distinct players {len(players)}")
print("skipped:", reasons)
