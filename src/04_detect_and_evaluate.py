"""Step 4 - unsupervised detection (Isolation Forest, LOF), LDA topic features, risk score and evaluation.

Split by PLAYER (no player appears in both train and test) to avoid leakage. Models are fit on train
features without labels; labels (simulated assistance) are used only to evaluate on the test players.
"""
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from common import DATA, RESULTS, save_json

SEED, N_TOPICS, ALERT_PCT = 7, 8, 90
f = pd.read_csv(os.path.join(DATA, "game_side_features.csv"))
ENGINE = ["mean_cpl", "median_cpl", "std_cpl", "top1_rate", "top3_rate", "accurate_rate", "mistake_rate", "blunder_rate",
          "critical_top1", "middlegame_cpl", "max_top1_streak"]
CONTEXT = ["elo", "opp_elo", "n_moves"]

tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED).split(f, groups=f.player))
tr, te = f.iloc[tr_idx].copy(), f.iloc[te_idx].copy()
assert not set(tr.player) & set(te.player)

# ---- rating-adjusted engine similarity: compare each game-side with players of a similar rating (train statistics only)
band = lambda e: np.clip((e // 200) * 200, 1400, 2000)   # 2000 = "2000+" (few games above 2200 in 2013)
tr["band"], te["band"] = band(tr.elo), band(te.elo)
stats = tr.groupby("band")[["top1_rate", "mean_cpl"]].agg(["mean", "std"])
for d in (tr, te):
    m = stats.loc[d.band]
    d["top1_z"] = (d.top1_rate.values - m[("top1_rate", "mean")].values) / m[("top1_rate", "std")].values
    d["cpl_z"] = -(d.mean_cpl.values - m[("mean_cpl", "mean")].values) / m[("mean_cpl", "std")].values  # + = better than band

# ---- LDA topics (fit on train documents only)
def lda_topics(col):
    cv = CountVectorizer(token_pattern=r"[^ ]+", lowercase=False, min_df=3)
    Xtr = cv.fit_transform(tr[col]); Xte = cv.transform(te[col])
    lda = LatentDirichletAllocation(n_components=N_TOPICS, learning_method="batch", max_iter=50, random_state=SEED).fit(Xtr)
    vocab = np.array(cv.get_feature_names_out())
    tops = {f"topic_{k}": list(vocab[np.argsort(-comp)[:8]]) for k, comp in enumerate(lda.components_)}
    return lda.transform(Xtr), lda.transform(Xte), tops, float(lda.perplexity(Xte))

T_tr_q, T_te_q, topics_q, perp_q = lda_topics("doc_quality")
T_tr_m, T_te_m, topics_m, perp_m = lda_topics("doc_motif")
tcols = [f"lda_{k}" for k in range(N_TOPICS)]
tr[tcols], te[tcols] = T_tr_q, T_te_q
# the topic whose top tokens are dominated by engine-best moves ('_B') -> its share is the 'engine-style topic'
eng_topic = int(np.argmax([sum(t.endswith("_B") for t in topics_q[f"topic_{k}"]) for k in range(N_TOPICS)]))

def ranks(train_scores, scores):
    """Percentile (0-100) of each score relative to the train distribution."""
    s = np.sort(train_scores); return 100 * np.searchsorted(s, scores, side="right") / len(s)

def detect(cols, name):
    sc = RobustScaler().fit(tr[cols]); Xtr, Xte = sc.transform(tr[cols]), sc.transform(te[cols])
    iso = IsolationForest(n_estimators=400, contamination="auto", random_state=SEED).fit(Xtr)
    lof = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(Xtr)
    s_iso_tr, s_iso = -iso.score_samples(Xtr), -iso.score_samples(Xte)
    s_lof_tr, s_lof = -lof.score_samples(Xtr), -lof.score_samples(Xte)
    r_iso, r_lof = ranks(s_iso_tr, s_iso), ranks(s_lof_tr, s_lof)
    r_iso_tr, r_lof_tr = ranks(s_iso_tr, s_iso_tr), ranks(s_lof_tr, s_lof_tr)
    out = {f"{name}|IsolationForest": (r_iso_tr, r_iso), f"{name}|LOF": (r_lof_tr, r_lof),
           f"{name}|IF+LOF": ((r_iso_tr + r_lof_tr) / 2, (r_iso + r_lof) / 2)}
    # direction-aware risk: anomalies that are WORSE than the rating band (e.g. blunder-heavy games) are down-weighted
    dir_tr = np.where((tr.top1_z + tr.cpl_z).values > 0, 1.0, 0.5); dir_te = np.where((te.top1_z + te.cpl_z).values > 0, 1.0, 0.5)
    out[f"{name}|IF+LOF direction-aware"] = ((r_iso_tr + r_lof_tr) / 2 * dir_tr, (r_iso + r_lof) / 2 * dir_te)
    return out

def evaluate(risk_tr, risk_te):
    y = te.label.values; thr = np.percentile(risk_tr, ALERT_PCT); pred = (risk_te >= thr).astype(int)
    k = int(round(0.10 * len(te))); top = np.argsort(-risk_te)[:k]
    by_rate = {str(r): float(pred[te.assist_rate.values == r].mean()) for r in sorted(te.assist_rate[te.label == 1].unique())}
    return {"PR_AUC": average_precision_score(y, risk_te), "ROC_AUC": roc_auc_score(y, risk_te),
            "precision_at_top10pct": float(y[top].mean()), "alert_threshold_train_pct": ALERT_PCT,
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "false_positive_rate": float(pred[y == 0].mean()), "alerts": int(pred.sum()),
            "recall_by_assist_rate": by_rate, "base_rate": float(y.mean())}

results, risks = {}, {}
for name, cols in [("engine", ENGINE + CONTEXT + ["top1_z", "cpl_z"]), ("engine+LDA", ENGINE + CONTEXT + ["top1_z", "cpl_z"] + tcols)]:
    for k, (rtr, rte) in detect(cols, name).items():
        results[k] = evaluate(rtr, rte); risks[k] = rte
# LDA alone: share of the engine-style topic as a score
results["LDA engine-style topic share"] = evaluate(ranks(tr[f"lda_{eng_topic}"].values, tr[f"lda_{eng_topic}"].values),
                                                   ranks(tr[f"lda_{eng_topic}"].values, te[f"lda_{eng_topic}"].values))
# supervised reference (uses labels; NOT part of the unsupervised system) - an upper-bound comparison
cols = ENGINE + CONTEXT + ["top1_z", "cpl_z"]; sc = RobustScaler().fit(tr[cols])
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(tr[cols]), tr.label)
p_tr, p_te = lr.predict_proba(sc.transform(tr[cols]))[:, 1], lr.predict_proba(sc.transform(te[cols]))[:, 1]
results["(reference) supervised logistic regression"] = evaluate(p_tr, p_te)

best = max((k for k in results if not k.startswith("(")), key=lambda k: results[k]["PR_AUC"])
te["risk_score"] = risks.get(best, risks["engine|IF+LOF direction-aware"]).round(1)
te["risk_band"] = pd.cut(te.risk_score, [-1, 70, 90, 101], labels=["low", "medium", "high"])
te.drop(columns=["doc_motif", "doc_quality"]).to_csv(os.path.join(RESULTS, "test_scores.csv"), index=False)
save_json("detection_metrics.json", {
    "split": {"train_game_sides": len(tr), "test_game_sides": len(te), "train_players": int(tr.player.nunique()),
              "test_players": int(te.player.nunique()), "player_overlap": 0},
    "best_unsupervised": best, "results": results,
    "lda": {"n_topics": N_TOPICS, "engine_style_topic": eng_topic, "perplexity_quality_tokens": perp_q, "perplexity_motif_tokens": perp_m,
            "topics_quality_tokens": topics_q, "topics_motif_tokens": topics_m}})
for k, v in results.items():
    print(f"{k:48s} PR-AUC {v['PR_AUC']:.3f}  ROC-AUC {v['ROC_AUC']:.3f}  P@10% {v['precision_at_top10pct']:.2f}  "
          f"P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['F1']:.2f} FPR {v['false_positive_rate']:.3f}")
print("best unsupervised:", best, "| base rate", round(results[best]["base_rate"], 3))
