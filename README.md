# Chess Cheating Detection System

An unsupervised machine-learning pipeline that flags **possible engine-assisted play** in online chess games for **human review**.

The pipeline:
- analyses every move of real Lichess games with **Stockfish**;
- builds move- and game-level behavioural features;
- detects unusual play with **Isolation Forest** and **Local Outlier Factor**;
- discovers recurring move patterns with **Latent Dirichlet Allocation (LDA)**;
- stores everything in **PostgreSQL**;
- shows the evidence behind each alert in a **Streamlit** review dashboard.

> An anomaly score is an investigation lead, not proof of cheating. Strong players legitimately find engine-like moves.

## Results (measured, test set of 215 unseen players)

| Model (unsupervised; labels used only for evaluation) | PR-AUC | ROC-AUC | Precision @ top 10% | Recall* | FPR* |
|---|---|---|---|---|---|
| Random (base rate) | 0.237 | 0.500 | 0.24 | – | – |
| Isolation Forest | 0.338 | 0.669 | 0.40 | 0.18 | 10.6% |
| Local Outlier Factor | 0.224 | 0.468 | 0.14 | 0.08 | 13.3% |
| IF + LOF | 0.263 | 0.575 | 0.19 | 0.10 | 12.4% |
| IF + LOF, direction-aware | 0.507 | 0.752 | 0.65 | 0.30 | 4.8% |
| **IF + LOF, direction-aware + LDA topics** | **0.553** | **0.759** | **0.67** | **0.28** | **4.5%** |
| LDA "engine-style topic" share alone | 0.444 | 0.709 | 0.53 | 0.17 | 3.9% |
| *(reference)* supervised logistic regression | 0.852 | 0.923 | 0.98 | 0.46 | 0.3% |

\*Alert threshold = 90th percentile of the training risk distribution. At that threshold, recall rises with assistance level: 16% (20% of moves assisted) → 28% (40%) → 43% (60%).

**What the results show**
- **Plain outlier detection is weak.** Isolation Forest and LOF also flag unusually *bad* play (blunder-heavy games), which is anomalous but not cheating.
- **Direction-awareness fixes that.** Down-weighting anomalies that play *worse* than the player's rating band roughly doubles PR-AUC (0.263 → 0.507).
- **LDA helps further.** Adding the LDA topic proportions raises PR-AUC to 0.553. One topic learned on its own to collect engine-best middlegame moves (`P_m_B`, `Q_m_B`, …).
- **There is a gap to the supervised reference** (0.852). That's the price of not having labels, and it's why the system ranks games for review rather than deciding.

## Data and ground truth

- **Games:** Lichess open database, January 2013 (CC0). 121,332 games were scanned; 800 rated games were sampled.
  - Filters: at least 5-minute time control, both players rated ≥ 1500, at least 40 plies, normal termination.
  - This gives 714 players, 1,600 player-game sides and 51,307 analysed moves.
  - Usernames are replaced by one-way pseudonyms.
- **Engine analysis:** Stockfish 19, fixed depth 10, MultiPV 3, from ply 16. Per move it records centipawn loss, top-1/top-3 match and the gap between the best and second-best move ("critical" positions).
- **Labels (simulated):** no public "cheated" labels exist, and real players are never labelled here.
  - A random 20% of game-sides (341) received simulated engine assistance.
  - In each, 20%, 40% or 60% of the moves after ply 20 were replaced by Stockfish's best move (4,084 moves).
  - *Limitation:* the rest of the game is not replayed after a replaced move.
- **No leakage:** the train/test split is **by player** (499 / 215 players, no overlap). Rating-band statistics, scalers, LDA and the outlier models are all fit on training players only.
- **Missing feature:** the 2013 data has no move clocks, so move-time features are not used. The `moves.time_spent_ms` column is ready for newer data.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_extract_games.py` | Stream the `.pgn.zst` dump, filter, pseudonymise, sample |
| 2 | `src/02_analyse_moves.py` | Run Stockfish on every position (6 parallel engines), compute move features |
| 3 | `src/03_build_features.py` | Simulate assistance, aggregate player-game features, build LDA token documents |
| 4 | `src/04_detect_and_evaluate.py` | Fit Isolation Forest, LOF and LDA; compute the risk score; evaluate and run ablations |
| 5 | `src/05_load_database.py` | Load all tables into PostgreSQL (`db/schema.sql`) |
| – | `app/dashboard.py` | Streamlit review queue: alerts, evidence, move table and centipawn-loss chart |

**Features per player-game:**
- mean, median and std of centipawn loss;
- top-1 and top-3 engine-match rates;
- accurate, mistake and blunder rates;
- top-1 match in critical positions;
- middlegame centipawn loss;
- longest streak of engine-best moves;
- rating and opponent rating;
- rating-band z-scores for engine match and accuracy.

**LDA:**
- Each player-game is a document, and each move is a token: piece, capture, check, game phase and engine-quality bucket (for example `Q+_m_B` is a checking queen move in the middlegame that was the engine's best move).
- The model uses 8 topics, fit on training players.
- A motif-only variant without quality buckets was also fit for comparison.

**Risk score (0–100):** the average of the Isolation Forest and LOF percentile ranks, halved when the game is *worse* than the player's rating band. Bands: high ≥ 90, medium 70–90.

## Database (PostgreSQL)

The schema has seven tables: `students`, `games` (with a `pgn_object_key` for raw PGN in S3-style storage), `moves`, `move_analysis`, `player_features`, `detection_results` and `review_events`. It uses foreign keys, check constraints, and indexes on player, game and time.

Loaded counts: 714 students, 800 games, 51,307 moves and engine analyses, and 434 scored test game-sides. There are 0 orphan rows.

## Run it

```powershell
pip install -r requirements.txt
```

Download `lichess_db_standard_rated_2013-01.pgn.zst` from database.lichess.org into `data_raw/`, and Stockfish into `engine/` (or set `STOCKFISH_PATH`). Then run:

```powershell
cd src; python 01_extract_games.py 800; python 02_analyse_moves.py 6; python 03_build_features.py; python 04_detect_and_evaluate.py
```

```powershell
docker compose up -d db; python 05_load_database.py
```

```powershell
streamlit run app/dashboard.py
```

## Limitations and next steps

- **Simulated labels.** Real adjudicated cases are needed to validate precision in practice.
- **No move-time data.** Add clock-based features using newer Lichess months.
- **Shallow engine.** Depth 10 is fast but approximate; deeper analysis would reduce noise in centipawn loss.
- **No per-player baseline.** Comparisons are against the player's *own* history only through rating bands. A per-player history requires more games per player.
