"""Step 2 - chess analysis: evaluate every position with Stockfish (fixed depth, MultiPV 3) and derive move-level features.

For each move from ply START_PLY onward:
  eval_best   : best evaluation available to the mover (centipawns, mover's point of view; mate = +/-1000)
  eval_after  : evaluation after the move actually played (= -eval_best of the next position)
  cpl         : centipawn loss = max(0, eval_best - eval_after), capped at 1000
  top1 / top3 : played move equals the engine's best / is among the top-3 candidates
  gap12       : eval_best - second-best (large gap = 'critical' position with one good move)
Consistent engine settings (depth, MultiPV, version) are recorded in the output.
"""
import os, sys, json, time
from multiprocessing import Pool
import chess, chess.engine
import pandas as pd
from common import DATA, STOCKFISH

DEPTH, MULTIPV, START_PLY, MAX_PLY, CAP = 10, 3, 16, 160, 1000
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 2)
_engine = None


def _init():
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _engine.configure({"Threads": 1, "Hash": 32})


def _score(info, color):
    s = info["score"].pov(color).score(mate_score=CAP)
    return max(-CAP, min(CAP, s))


def _phase(board, ply):
    if ply < 24:
        return "opening"
    nonpawn = sum(len(board.pieces(pt, c)) * v for pt, v in ((chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
                  for c in (chess.WHITE, chess.BLACK))
    return "endgame" if nonpawn <= 26 else "middlegame"


def analyse_game(g):
    board = chess.Board(); moves = g["moves"][:MAX_PLY]
    for mv in moves[:START_PLY]:
        board.push_uci(mv)
    evals = []  # per position from START_PLY .. len(moves): (best, second, [top uci])
    b = board.copy()
    for i in range(START_PLY, len(moves) + 1):
        if b.is_game_over():
            res = b.result(claim_draw=False)
            val = 0 if res == "1/2-1/2" else -CAP          # side to move is checkmated
            evals.append((val, None, []))
        else:
            infos = _engine.analyse(b, chess.engine.Limit(depth=DEPTH), multipv=MULTIPV)
            sc = [_score(inf, b.turn) for inf in infos]
            evals.append((sc[0], sc[1] if len(sc) > 1 else None, [inf["pv"][0].uci() for inf in infos if inf.get("pv")]))
        if i < len(moves):
            b.push_uci(moves[i])
    rows = []
    b = board.copy()
    for k, i in enumerate(range(START_PLY, len(moves))):
        mv = chess.Move.from_uci(moves[i]); best, second, tops = evals[k]
        after = -evals[k + 1][0]
        piece = b.piece_at(mv.from_square)
        rows.append({"game_id": g["game_id"], "ply": i, "side": "white" if i % 2 == 0 else "black",
                     "uci": moves[i], "best_uci": tops[0] if tops else None,
                     "eval_best": best, "eval_second": second, "eval_after": after,
                     "cpl": max(0, min(CAP, best - after)), "top1": int(bool(tops) and moves[i] == tops[0]),
                     "top3": int(moves[i] in tops), "gap12": (best - second) if second is not None else None,
                     "piece": piece.symbol().upper() if piece else "?", "capture": int(b.is_capture(mv)),
                     "check": int(b.gives_check(mv)), "phase": _phase(b, i), "n_legal": b.legal_moves.count()})
        b.push(mv)
    return rows


if __name__ == "__main__":
    games = [json.loads(l) for l in open(os.path.join(DATA, "games.jsonl"), encoding="utf8")]
    if len(sys.argv) > 2:
        games = games[: int(sys.argv[2])]
    t0 = time.time(); out = []
    with Pool(WORKERS, initializer=_init) as pool:
        for n, rows in enumerate(pool.imap_unordered(analyse_game, games, chunksize=2), 1):
            out.extend(rows)
            if n % 50 == 0:
                print(f"{n}/{len(games)} games, {len(out)} moves, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(out).sort_values(["game_id", "ply"])
    df.to_csv(os.path.join(DATA, "move_analysis.csv"), index=False)
    meta = {"engine": "Stockfish 19", "depth": DEPTH, "multipv": MULTIPV, "start_ply": START_PLY, "max_ply": MAX_PLY,
            "games": len(games), "moves_analysed": len(df), "workers": WORKERS, "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(DATA, "analysis_meta.json"), "w"), indent=1)
    print(meta)
