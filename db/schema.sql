-- Chess Cheating Detection System: PostgreSQL schema
-- Raw PGN files stay in object storage (S3-compatible); the database keeps their keys and all derived records.

DROP TABLE IF EXISTS review_events, detection_results, player_features, move_analysis, moves, games, students CASCADE;

CREATE TABLE students (
    student_id      TEXT PRIMARY KEY,               -- pseudonymous player id (never a real username)
    current_rating  INTEGER,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE games (
    game_id          TEXT PRIMARY KEY,
    white_student_id TEXT NOT NULL REFERENCES students(student_id),
    black_student_id TEXT NOT NULL REFERENCES students(student_id),
    white_rating     INTEGER,
    black_rating     INTEGER,
    result           TEXT CHECK (result IN ('1-0', '0-1', '1/2-1/2')),
    played_at        TIMESTAMPTZ,
    time_control     TEXT,
    eco              TEXT,
    pgn_object_key   TEXT                             -- e.g. s3://bucket/pgn/<game_id>.pgn
);

CREATE TABLE moves (
    move_id         BIGSERIAL PRIMARY KEY,
    game_id         TEXT NOT NULL REFERENCES games(game_id),
    ply_number      INTEGER NOT NULL,
    side            TEXT CHECK (side IN ('white', 'black')),
    uci             TEXT NOT NULL,
    piece           TEXT,
    is_capture      BOOLEAN,
    gives_check     BOOLEAN,
    phase           TEXT,
    time_spent_ms   INTEGER,                          -- NULL: the 2013 Lichess dump has no clock data
    UNIQUE (game_id, ply_number)
);

CREATE TABLE move_analysis (
    move_id          BIGINT PRIMARY KEY REFERENCES moves(move_id),
    engine           TEXT,
    engine_depth     INTEGER,
    engine_best_uci  TEXT,
    eval_best_cp     INTEGER,
    eval_after_cp    INTEGER,
    centipawn_loss   INTEGER CHECK (centipawn_loss >= 0),
    best_move_match  BOOLEAN,
    top3_match       BOOLEAN,
    gap_best_second  INTEGER,
    simulated_assist BOOLEAN DEFAULT FALSE,           -- TRUE only in the evaluation set with simulated engine help
    analyzed_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE player_features (
    student_id       TEXT REFERENCES students(student_id),
    game_id          TEXT REFERENCES games(game_id),
    side             TEXT,
    mean_cpl         REAL,
    top1_rate        REAL,
    top3_rate        REAL,
    accurate_rate    REAL,
    blunder_rate     REAL,
    critical_top1    REAL,
    top1_z_vs_band   REAL,
    feature_version  TEXT,
    PRIMARY KEY (game_id, side)
);

CREATE TABLE detection_results (
    result_id       BIGSERIAL PRIMARY KEY,
    student_id      TEXT REFERENCES students(student_id),
    game_id         TEXT REFERENCES games(game_id),
    side            TEXT,
    anomaly_score   REAL,                             -- risk score 0-100 (percentile vs training population)
    risk_band       TEXT CHECK (risk_band IN ('low', 'medium', 'high')),
    model_version   TEXT,
    created_at      TIMESTAMPTZ DEFAULT now(),
    review_status   TEXT DEFAULT 'pending' CHECK (review_status IN ('pending', 'cleared', 'escalated'))
);

CREATE TABLE review_events (
    review_id    BIGSERIAL PRIMARY KEY,
    result_id    BIGINT REFERENCES detection_results(result_id),
    reviewer_id  TEXT,
    decision     TEXT CHECK (decision IN ('cleared', 'escalated', 'needs_more_data')),
    notes        TEXT,
    reviewed_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX ix_games_white ON games(white_student_id);
CREATE INDEX ix_games_black ON games(black_student_id);
CREATE INDEX ix_games_played ON games(played_at);
CREATE INDEX ix_moves_game ON moves(game_id);
CREATE INDEX ix_results_student ON detection_results(student_id);
CREATE INDEX ix_results_band ON detection_results(risk_band, anomaly_score DESC);
