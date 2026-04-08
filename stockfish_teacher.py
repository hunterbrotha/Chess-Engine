"""
Stockfish teacher — wraps the stockfish engine for move suggestions
and position evaluation used during training.
"""

import chess
import chess.engine
from pathlib import Path


# Common install locations; add yours if different
_SF_CANDIDATES = [
    "stockfish",                        # on PATH
    "/usr/games/stockfish",
    "/usr/local/bin/stockfish",
    "/opt/homebrew/bin/stockfish",      # macOS Homebrew
    r"C:\Users\%USERNAME%\stockfish\stockfish.exe",
]


def find_stockfish() -> str:
    import shutil, os
    for path in _SF_CANDIDATES:
        expanded = os.path.expandvars(path)
        if shutil.which(expanded) or Path(expanded).exists():
            return expanded
    raise FileNotFoundError(
        "Stockfish not found. Install it and make sure it is on your PATH.\n"
        "  Linux:  sudo apt install stockfish\n"
        "  macOS:  brew install stockfish\n"
        "  Win:    https://stockfishchess.org/download/"
    )


class StockfishTeacher:
    """
    Thin wrapper around Stockfish used as a teacher/evaluator.

    Parameters
    ----------
    elo : int
        Skill level presented to Stockfish for move generation.
        1320 ≈ the target 1200-ELO playing strength after noise.
    depth : int
        Search depth for evaluation calls (deeper = more accurate but slower).
    path : str | None
        Explicit path to the Stockfish binary; auto-detected if None.
    """

    def __init__(self, elo: int = 1320, depth: int = 10, path: str | None = None):
        self.elo   = elo
        self.depth = depth
        sf_path    = path or find_stockfish()
        self.engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})

    # ── Public API ─────────────────────────────────────────────────────────────

    def best_move(self, board: chess.Board) -> chess.Move | None:
        """Return Stockfish's recommended move for the position."""
        if board.is_game_over():
            return None
        result = self.engine.play(
            board,
            chess.engine.Limit(depth=self.depth),
        )
        return result.move

    def evaluate(self, board: chess.Board) -> float:
        """
        Centipawn evaluation from White's perspective, clamped to [-10, 10].
        Returns a float; positive = White is winning.
        """
        if board.is_game_over():
            outcome = board.outcome()
            if outcome is None or outcome.winner is None:
                return 0.0
            return 10.0 if outcome.winner == chess.WHITE else -10.0

        info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        score = info["score"].white()

        if score.is_mate():
            return 10.0 if score.mate() > 0 else -10.0

        cp = score.score(mate_score=10_000)
        return max(-10.0, min(10.0, cp / 100.0))

    def evaluate_normalized(self, board: chess.Board) -> float:
        """Evaluation in [-1, 1], suitable as a NN value target."""
        raw = self.evaluate(board)
        return raw / 10.0

    def close(self):
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
