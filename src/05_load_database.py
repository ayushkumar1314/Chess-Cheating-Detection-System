"""Step 5 - load games, moves, engine analysis, features and detection results into PostgreSQL (db/schema.sql)."""
import os, json
import pandas as pd
from sqlalchemy import create_engine, text
from common import ROOT, DATA, RESULTS

URL = os.environ.get("DATABASE_URL", "postgresql+psycopg://chess:change_me_local_only@localhost:5435/chess_cheating")
eng = create_engine(URL)
meta = json.load(open(os.path.join(DATA, "analysis_meta.json")))
games = [json.loads(l) for l in open(os.path.join(DATA, "games.jsonl"), encoding="utf8")]
mv = pd.read_csv(os.path.join(DATA, "move_analysis_with_simulation.csv"))
feat = pd.read_csv(os.path.join(DATA, "game_side_features.csv"))
scores = pd.read_csv(os.path.join(RESULTS, "test_scores.csv"))
metrics = json.load(open(os.path.join(RESULTS, "detection_metrics.json")))

with eng.begin() as c:
    c.execute(text(open(os.path.join(ROOT, "db", "schema.sql"), encoding="utf8").read()))

students = {}
for g in games:
    students[g["white"]] = g["white_elo"]; students[g["black"]] = g["black_elo"]
pd.DataFrame({"student_id": list(students), "current_rating": list(students.values())}).to_sql("students", eng, if_exists="append", index=False)
gdf = pd.DataFrame([{"game_id": g["game_id"], "white_student_id": g["white"], "black_student_id": g["black"], "white_rating": g["white_elo"],
                     "black_rating": g["black_elo"], "result": g["result"],
                     "played_at": pd.to_datetime(g["played_at"], format="%Y.%m.%d %H:%M:%S", utc=True),
                     "time_control": g["time_control"], "eco": g["eco"], "pgn_object_key": f"s3://chess-pgn/2013-01/{g['game_id']}.pgn"} for g in games])
gdf.to_sql("games", eng, if_exists="append", index=False)

m = mv.rename(columns={"ply": "ply_number"})
m[["game_id", "ply_number", "side", "uci", "piece"]].assign(
    is_capture=m.capture.astype(bool), gives_check=m.check.astype(bool), phase=m.phase).to_sql("moves", eng, if_exists="append", index=False, chunksize=5000)
ids = pd.read_sql("SELECT move_id, game_id, ply_number FROM moves", eng)
a = m.merge(ids, on=["game_id", "ply_number"])
pd.DataFrame({"move_id": a.move_id, "engine": meta["engine"], "engine_depth": meta["depth"], "engine_best_uci": a.best_uci,
              "eval_best_cp": a.eval_best, "eval_after_cp": a.eval_after, "centipawn_loss": a.cpl, "best_move_match": a.top1.astype(bool),
              "top3_match": a.top3.astype(bool), "gap_best_second": a.gap12, "simulated_assist": a.assisted_move.astype(bool)}
             ).to_sql("move_analysis", eng, if_exists="append", index=False, chunksize=5000)

pf = scores[["player", "game_id", "side", "mean_cpl", "top1_rate", "top3_rate", "accurate_rate", "blunder_rate", "critical_top1", "top1_z"]]
pf.rename(columns={"player": "student_id", "top1_z": "top1_z_vs_band"}).assign(feature_version="v1").to_sql("player_features", eng, if_exists="append", index=False)
scores[["player", "game_id", "side", "risk_score", "risk_band"]].rename(columns={"player": "student_id", "risk_score": "anomaly_score"}).assign(
    model_version=metrics["best_unsupervised"]).to_sql("detection_results", eng, if_exists="append", index=False)

with eng.connect() as c:
    counts = {t: c.execute(text(f"SELECT count(*) FROM {t}")).scalar() for t in
              ["students", "games", "moves", "move_analysis", "player_features", "detection_results", "review_events"]}
    fk = c.execute(text("SELECT count(*) FROM moves mo LEFT JOIN games g USING (game_id) WHERE g.game_id IS NULL")).scalar()
print(counts, "| orphan moves:", fk)
json.dump(counts, open(os.path.join(RESULTS, "database_counts.json"), "w"), indent=1)
