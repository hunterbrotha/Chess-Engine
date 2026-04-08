"""
Neural network model for the chess engine.
Input: 8x8x12 board tensor (12 piece-type planes)
Output: policy logits over 4096 move indices + scalar value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class ChessNet(nn.Module):
    """
    Lightweight dual-head network (policy + value).
    6 residual blocks, 128 channels — fast to train on CPU.
    """
    CHANNELS   = 128
    NUM_BLOCKS = 6
    POLICY_DIM = 4096  # 64 from-squares × 64 to-squares

    def __init__(self):
        super().__init__()
        # Input stem
        self.stem = nn.Sequential(
            nn.Conv2d(12, self.CHANNELS, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.CHANNELS),
            nn.ReLU(),
        )
        # Residual tower
        self.res_blocks = nn.Sequential(
            *[ResBlock(self.CHANNELS) for _ in range(self.NUM_BLOCKS)]
        )
        # Policy head
        self.policy_conv = nn.Conv2d(self.CHANNELS, 32, 1, bias=False)
        self.policy_bn   = nn.BatchNorm2d(32)
        self.policy_fc   = nn.Linear(32 * 64, self.POLICY_DIM)

        # Value head
        self.value_conv = nn.Conv2d(self.CHANNELS, 4, 1, bias=False)
        self.value_bn   = nn.BatchNorm2d(4)
        self.value_fc1  = nn.Linear(4 * 64, 64)
        self.value_fc2  = nn.Linear(64, 1)

    def forward(self, x):
        """
        x: (B, 12, 8, 8) float tensor
        Returns:
            policy_logits: (B, 4096)
            value:         (B,) in [-1, 1]
        """
        x = self.stem(x)
        x = self.res_blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value


# ── Board encoding helpers ─────────────────────────────────────────────────────

import chess
import numpy as np

PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convert a chess.Board to a (1, 12, 8, 8) float tensor."""
    planes = np.zeros((12, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        row, col = divmod(sq, 8)
        planes[plane, row, col] = 1.0
    return torch.from_numpy(planes).unsqueeze(0)


def move_to_index(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square


def index_to_move(idx: int) -> chess.Move:
    from_sq = idx // 64
    to_sq   = idx % 64
    return chess.Move(from_sq, to_sq)
