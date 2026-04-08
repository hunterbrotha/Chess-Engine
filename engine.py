"""
Engine — selects moves during a live game using the trained neural network.
Only legal moves are ever considered. Temperature controls playing strength.
"""

import random
import chess
import numpy as np
import torch
from pathlib import Path

from model import ChessNet, board_to_tensor, move_to_index

CHECKPOINT = Path("model.pt")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ChessEngine:
    """
    Plays chess using the trained neural net.

    Parameters
    ----------
    temperature : float
        Controls randomness. Higher = more random (weaker).
        ~1.5–2.0  → ~1200 ELO feel
        ~0.5      → plays much stronger / more deterministic
    top_k : int | None
        If set, sample only from the top-k legal moves by policy score.
        Helps avoid very bad blunders while keeping variety.
    """

    def __init__(self, temperature: float = 1.8, top_k: int | None = 5):
        self.temperature = temperature
        self.top_k       = top_k
        self.net         = ChessNet().to(DEVICE)
        self.net.eval()

        if CHECKPOINT.exists():
            self.net.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
            print(f"Engine loaded model from {CHECKPOINT}")
        else:
            print("No checkpoint found — engine will play randomly until trained.")

    def select_move(self, board: chess.Board) -> chess.Move:
        """Return a legal move chosen by the engine."""
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("No legal moves — game should be over.")
        if len(legal) == 1:
            return legal[0]

        tensor = board_to_tensor(board).to(DEVICE)
        with torch.no_grad():
            logits, values = self.net(tensor)

        logits = logits.squeeze(0).cpu()

        # Score each legal move
        scores = {}
        for move in legal:
            idx = move_to_index(move)
            scores[move] = logits[idx].item()

        # Optional top-k filtering
        sorted_moves = sorted(scores, key=scores.__getitem__, reverse=True)
        if self.top_k:
            sorted_moves = sorted_moves[: self.top_k]

        # Softmax with temperature over filtered candidates
        raw = np.array([scores[m] for m in sorted_moves])
        raw = raw - raw.max()  # numerical stability
        probs = np.exp(raw / self.temperature)
        probs /= probs.sum()

        chosen = np.random.choice(len(sorted_moves), p=probs)
        return sorted_moves[chosen]

    def evaluate_position(self, board: chess.Board) -> float:
        """Return the engine's value estimate in [-1, 1] (positive = side to move is winning)."""
        tensor = board_to_tensor(board).to(DEVICE)
        with torch.no_grad():
            _, value = self.net(tensor)
        return value.item()
