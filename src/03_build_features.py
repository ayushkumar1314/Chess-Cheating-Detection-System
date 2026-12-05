"""Step 3 - labels by simulation, player-game features, and LDA token documents.

Ground truth: no public 'this game was cheated' labels exist, and real players are never labelled here.
Evaluation labels are created by SIMULATED engine assistance: for a random 20% of game-sides, a fraction r
(20%, 40% or 60%) of that side's post-opening moves is replaced by the engine's best move (cpl = 0, top-1 match).
Limitation: replacing a move does not replay the rest of the game; the opponent's later moves stay as recorded.
"""
import os, json
import numpy as np, pandas as pd
from common import DATA, RESULTS

rng = np.random.default_rng(42)
ASSIST_SHARE, RATES, ASSIST_FROM_PLY = 0.20, [0.2, 0.4, 0.6], 20

games = {g["game_id"]: g for g in (json.loads(l) for l in open(os.path.join(DATA, "games.jsonl"), encoding="utf8"))}
mv = pd.read_csv(os.path.join(DATA, "move_analysis.csv"))
mv = mv[mv.game_id.isin(games)].copy()

# ---- game-sides and simulated assistance
sides = mv[["game_id", "side"]].drop_duplicates().reset_index(drop=True)
sides["label"] = 0; sides["assist_rate"] = 0.0
pick = rng.random(len(sides)) < ASSIST_SHARE
sides.loc[pick, "label"] = 1
sides.loc[pick, "assist_rate"] = rng.choice(RATES, pick.sum())
mv = mv.merge(sides, on=["game_id", "side"])
mv["assisted_move"] = 0
for (gid, side), grp in mv[mv.label == 1].groupby(["game_id", "side"]):
    rate = grp.assist_rate.iloc[0]
    elig = grp[(grp.ply >= ASSIST_FROM_PLY) & grp.best_uci.notna()]
    k = int(round(rate * len(elig)))
    if k == 0:
        continue
    idx = rng.choice(elig.index.values, k, replace=False)
    mv.loc[idx, ["cpl", "top1", "top3", "assisted_move"]] = [0, 1, 1, 1]
    mv.loc[idx, "uci"] = mv.loc[idx, "best_uci"]

# ---- features per game-side
def agg(g):
    crit = g[g.gap12 >= 100]
    mid = g[g.phase == "middlegame"]
    return pd.Series({
        "n_moves": len(g), "mean_cpl": g.cpl.mean(), "median_cpl": g.cpl.median(), "std_cpl": g.cpl.std(ddof=0),
        "top1_rate": g.top1.mean(), "top3_rate": g.top3.mean(),
        "accurate_rate": (g.cpl <= 10).mean(), "mistake_rate": (g.cpl >= 100).mean(), "blunder_rate": (g.cpl >= 200).mean(),
        "critical_n": len(crit), "critical_top1": crit.top1.mean() if len(crit) else np.nan,
        "middlegame_cpl": mid.cpl.mean() if len(mid) else np.nan,
        "max_top1_streak": max((len(s) for s in "".join(map(str, g.top1)).split("0")), default=0)})

feat = mv.groupby(["game_id", "side"]).apply(agg, include_groups=False).reset_index()
feat = feat.merge(sides, on=["game_id", "side"])
meta = pd.DataFrame([{"game_id": k, "white": v["white"], "black": v["black"], "white_elo": v["white_elo"], "black_elo": v["black_elo"],
                      "result": v["result"], "time_control": v["time_control"], "eco": v["eco"]} for k, v in games.items()])
feat = feat.merge(meta, on="game_id")
feat["player"] = np.where(feat.side == "white", feat.white, feat.black)
feat["elo"] = np.where(feat.side == "white", feat.white_elo, feat.black_elo)
feat["opp_elo"] = np.where(feat.side == "white", feat.black_elo, feat.white_elo)
feat["critical_top1"] = feat.critical_top1.fillna(feat.top1_rate)
feat["middlegame_cpl"] = feat.middlegame_cpl.fillna(feat.mean_cpl)

# ---- LDA documents: one document per game-side, one token per move
QUAL = lambda r: "B" if r.top1 else "T" if r.top3 else "G" if r.cpl < 50 else "M" if r.cpl < 200 else "X"
mv["tok_motif"] = mv.piece + np.where(mv.capture == 1, "x", "") + np.where(mv.check == 1, "+", "") + "_" + mv.phase.str[0]
mv["tok_quality"] = mv.tok_motif + "_" + mv.apply(QUAL, axis=1)
docs = mv.groupby(["game_id", "side"]).agg(doc_motif=("tok_motif", " ".join), doc_quality=("tok_quality", " ".join)).reset_index()
feat = feat.merge(docs, on=["game_id", "side"])

feat.to_csv(os.path.join(DATA, "game_side_features.csv"), index=False)
mv.drop(columns=["tok_motif", "tok_quality"]).to_csv(os.path.join(DATA, "move_analysis_with_simulation.csv"), index=False)
summary = {"game_sides": len(feat), "players": int(feat.player.nunique()), "assisted_game_sides": int(feat.label.sum()),
           "assist_rate_counts": feat[feat.label == 1].assist_rate.value_counts().sort_index().to_dict(),
           "moves": len(mv), "assisted_moves": int(mv.assisted_move.sum())}
json.dump(summary, open(os.path.join(RESULTS, "dataset_summary.json"), "w"), indent=1)
print(summary)
