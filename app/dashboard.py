"""Streamlit review dashboard: flagged games, the evidence behind each alert, and reviewer decisions.

Run:  streamlit run app/dashboard.py
Reads PostgreSQL (DATABASE_URL); falls back to the CSV outputs in results/ and data/ if the database is not available.
"""
import os, json
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("DATABASE_URL", "postgresql+psycopg://chess:change_me_local_only@localhost:5435/chess_cheating")
st.set_page_config(page_title="Chess Cheating Detection - Review", layout="wide")


@st.cache_data
def load():
    try:
        from sqlalchemy import create_engine
        eng = create_engine(URL)
        res = pd.read_sql("""SELECT d.result_id, d.student_id AS player, d.game_id, d.side, d.anomaly_score AS risk_score, d.risk_band,
                                    d.review_status, f.mean_cpl, f.top1_rate, f.top3_rate, f.accurate_rate, f.blunder_rate, f.critical_top1,
                                    f.top1_z_vs_band AS top1_z, g.white_rating, g.black_rating, g.time_control, g.eco
                             FROM detection_results d JOIN player_features f USING (game_id, side) JOIN games g USING (game_id)""", eng)
        moves = pd.read_sql("""SELECT m.game_id, m.ply_number AS ply, m.side, m.uci, a.engine_best_uci AS best_uci, a.centipawn_loss AS cpl,
                                      a.best_move_match AS top1, a.gap_best_second AS gap12, a.simulated_assist
                               FROM moves m JOIN move_analysis a USING (move_id)""", eng)
        return res, moves, "PostgreSQL"
    except Exception:
        res = pd.read_csv(os.path.join(ROOT, "results", "test_scores.csv")).rename(columns={})
        moves = pd.read_csv(os.path.join(ROOT, "data", "move_analysis_with_simulation.csv")).rename(columns={"assisted_move": "simulated_assist"})
        res["review_status"] = "pending"
        return res, moves, "CSV files"


res, moves, source = load()
metrics = json.load(open(os.path.join(ROOT, "results", "detection_metrics.json")))
st.title("Chess Cheating Detection - Review Queue")
st.caption(f"Data source: {source}. Scores are investigation leads for human review, not proof of cheating. "
           "Evaluation labels come from simulated engine assistance on real Lichess games.")

best = metrics["results"][metrics["best_unsupervised"]]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Game-sides scored (test players)", len(res))
c2.metric("High-risk alerts", int((res.risk_band == "high").sum()))
c3.metric("PR-AUC (simulated labels)", f"{best['PR_AUC']:.3f}")
c4.metric("Precision in top 10%", f"{best['precision_at_top10pct']:.2f}")

band = st.multiselect("Risk band", ["high", "medium", "low"], default=["high"])
q = res[res.risk_band.isin(band)].sort_values("risk_score", ascending=False)
cols = ["game_id", "side", "player", "risk_score", "risk_band", "top1_rate", "mean_cpl", "accurate_rate", "critical_top1", "top1_z", "review_status"]
st.dataframe(q[[c for c in cols if c in q.columns]].round(3), width='stretch', hide_index=True)

if len(q):
    pick = st.selectbox("Inspect a flagged game-side", (q.game_id + " / " + q.side).tolist())
    gid, side = pick.split(" / ")
    row = q[(q.game_id == gid) & (q.side == side)].iloc[0]
    st.subheader(f"Evidence for game {gid} ({side})")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Engine top-1 match", f"{row.top1_rate:.0%}")
    e2.metric("Mean centipawn loss", f"{row.mean_cpl:.0f}")
    e3.metric("Top-1 vs rating band (z)", f"{row.top1_z:+.2f}")
    e4.metric("Critical-position top-1", f"{row.critical_top1:.0%}")
    mv = moves[(moves.game_id == gid) & (moves.side == side)].sort_values("ply")
    st.line_chart(mv.set_index("ply")[["cpl"]], height=220)
    st.dataframe(mv[["ply", "uci", "best_uci", "cpl", "top1", "gap12", "simulated_assist"]], width='stretch', hide_index=True)
    st.info("Reviewer decision is recorded in review_events (cleared / escalated / needs_more_data). "
            "Strong players legitimately match engine moves; compare with the player's own history before acting.")
