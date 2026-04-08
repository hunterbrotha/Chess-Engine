"""
Trainer — combines imitation learning (copy Stockfish) and
reinforcement learning (self-play scored by Stockfish).

Usage
-----
    python trainer.py                    # default 50 games per cycle
    python trainer.py --games 100 --cycles 5
    python trainer.py --pgn my_games.pgn # bootstrap from existing PGN
"""

import argparse
import random
from pathlib import Path
from typing import NamedTuple

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import ChessNet, board_to_tensor, move_to_index
from stockfish_teacher import StockfishTeacher

CHECKPOINT = Path("model.pt")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data collection ────────────────────────────────────────────────────────────

class Sample(NamedTuple):
    board_tensor: torch.Tensor  # (12, 8, 8)
    move_index:   int
    value:        float         # [-1, 1]


def collect_imitation_game(teacher: StockfishTeacher) -> list[Sample]:
    """Play one full game where Stockfish chooses every move, recording samples."""
    board   = chess.Board()
    samples = []
    while not board.is_game_over(claim_draw=True):
        move = teacher.best_move(board)
        if move is None:
            break
        tensor = board_to_tensor(board).squeeze(0)  # (12,8,8)
        value  = teacher.evaluate_normalized(board)
        # Flip sign for Black (value is always from the side to move)
        if board.turn == chess.BLACK:
            value = -value
        samples.append(Sample(tensor, move_to_index(move), value))
        board.push(move)
    return samples


def collect_selfplay_game(
    net: ChessNet,
    teacher: StockfishTeacher,
    temperature: float = 1.2,
) -> list[Sample]:
    """
    Play a self-play game using the engine's own policy.
    Positions are stored; Stockfish evaluates them for value targets.
    """
    board   = chess.Board()
    history: list[tuple[torch.Tensor, chess.Move]] = []

    while not board.is_game_over(claim_draw=True) and len(history) < 200:
        legal = list(board.legal_moves)
        if not legal:
            break

        tensor = board_to_tensor(board)
        with torch.no_grad():
            logits, _ = net(tensor.to(DEVICE))

        # Mask illegal moves
        mask = torch.full((4096,), float("-inf"))
        for m in legal:
            mask[move_to_index(m)] = 0.0

        logits = logits.squeeze(0).cpu() + mask
        probs  = torch.softmax(logits / temperature, dim=0).numpy()

        # Sample from policy
        idx  = np.random.choice(4096, p=probs / probs.sum())
        move = chess.Move(idx // 64, idx % 64)

        # Validate (safety net)
        if move not in board.legal_moves:
            move = random.choice(legal)

        history.append((board_to_tensor(board).squeeze(0), move))
        board.push(move)

    # Score every position with Stockfish
    samples = []
    temp_board = chess.Board()
    for tensor, move in history:
        value = teacher.evaluate_normalized(temp_board)
        if temp_board.turn == chess.BLACK:
            value = -value
        samples.append(Sample(tensor, move_to_index(move), value))
        temp_board.push(move)
    return samples


def samples_from_pgn(pgn_path: str, teacher: StockfishTeacher, max_games: int = 200) -> list[Sample]:
    """Bootstrap training data from an existing PGN file."""
    samples = []
    with open(pgn_path) as f:
        count = 0
        while count < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            board = game.board()
            for move in game.mainline_moves():
                tensor = board_to_tensor(board).squeeze(0)
                value  = teacher.evaluate_normalized(board)
                if board.turn == chess.BLACK:
                    value = -value
                samples.append(Sample(tensor, move_to_index(move), value))
                board.push(move)
            count += 1
            print(f"  Loaded game {count}/{max_games}", end="\r")
    print()
    return samples


# ── Training ───────────────────────────────────────────────────────────────────

def build_dataset(samples: list[Sample]):
    boards  = torch.stack([s.board_tensor for s in samples])
    moves   = torch.tensor([s.move_index for s in samples], dtype=torch.long)
    values  = torch.tensor([s.value for s in samples],      dtype=torch.float)
    return TensorDataset(boards, moves, values)


def train_one_epoch(
    net:       ChessNet,
    loader:    DataLoader,
    optimizer: optim.Optimizer,
    policy_w:  float = 1.0,
    value_w:   float = 1.0,
) -> dict[str, float]:
    net.train()
    total_loss = policy_loss = value_loss = 0.0
    criterion_value = nn.MSELoss()

    for boards, moves, values in loader:
        boards, moves, values = boards.to(DEVICE), moves.to(DEVICE), values.to(DEVICE)
        optimizer.zero_grad()

        logits, pred_values = net(boards)

        p_loss = nn.functional.cross_entropy(logits, moves)
        v_loss = criterion_value(pred_values, values)
        loss   = policy_w * p_loss + value_w * v_loss

        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()

        total_loss  += loss.item()
        policy_loss += p_loss.item()
        value_loss  += v_loss.item()

    n = len(loader)
    return {
        "loss":         total_loss  / n,
        "policy_loss":  policy_loss / n,
        "value_loss":   value_loss  / n,
    }


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_training(
    games_per_cycle: int = 50,
    cycles:          int = 3,
    imitation_ratio: float = 0.5,   # fraction of games that use imitation
    epochs_per_cycle: int = 5,
    batch_size:      int = 256,
    lr:              float = 1e-3,
    pgn_path:        str | None = None,
):
    print(f"Device: {DEVICE}")

    # Load or create model
    net = ChessNet().to(DEVICE)
    if CHECKPOINT.exists():
        net.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
        print(f"Loaded checkpoint from {CHECKPOINT}")
    else:
        print("Starting fresh model.")

    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cycles * epochs_per_cycle)

    with StockfishTeacher() as teacher:
        all_samples: list[Sample] = []

        # Optional PGN bootstrap
        if pgn_path:
            print(f"\nLoading games from {pgn_path} …")
            all_samples += samples_from_pgn(pgn_path, teacher)
            print(f"  → {len(all_samples)} positions loaded")

        for cycle in range(1, cycles + 1):
            print(f"\n{'-'*50}")
            print(f"Cycle {cycle}/{cycles}  — collecting {games_per_cycle} games …")

            n_imitation = int(games_per_cycle * imitation_ratio)
            n_selfplay  = games_per_cycle - n_imitation
            cycle_samples: list[Sample] = []

            for i in tqdm(range(n_imitation), desc="Imitation games"):
                cycle_samples += collect_imitation_game(teacher)

            for i in tqdm(range(n_selfplay), desc="Self-play games"):
                cycle_samples += collect_selfplay_game(net, teacher)

            all_samples += cycle_samples
            # Keep a rolling window of last 100k positions
            if len(all_samples) > 100_000:
                all_samples = all_samples[-100_000:]

            print(f"  Dataset size: {len(all_samples)} positions")

            dataset = build_dataset(all_samples)
            loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

            for epoch in range(1, epochs_per_cycle + 1):
                metrics = train_one_epoch(net, loader, optimizer)
                scheduler.step()
                print(
                    f"  Epoch {epoch}/{epochs_per_cycle}  "
                    f"loss={metrics['loss']:.4f}  "
                    f"policy={metrics['policy_loss']:.4f}  "
                    f"value={metrics['value_loss']:.4f}"
                )

            torch.save(net.state_dict(), CHECKPOINT)
            print(f"  Checkpoint saved → {CHECKPOINT}")

    print("\nTraining complete.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the chess engine")
    parser.add_argument("--games",   type=int,   default=50,   help="Games per cycle")
    parser.add_argument("--cycles",  type=int,   default=3,    help="Training cycles")
    parser.add_argument("--epochs",  type=int,   default=5,    help="Epochs per cycle")
    parser.add_argument("--batch",   type=int,   default=256,  help="Batch size")
    parser.add_argument("--lr",      type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--pgn",     type=str,   default=None, help="Path to bootstrap PGN")
    parser.add_argument("--imitation-ratio", type=float, default=0.5,
                        help="Fraction of games using imitation (0-1)")
    args = parser.parse_args()

    run_training(
        games_per_cycle  = args.games,
        cycles           = args.cycles,
        epochs_per_cycle = args.epochs,
        batch_size       = args.batch,
        lr               = args.lr,
        pgn_path         = args.pgn,
        imitation_ratio  = args.imitation_ratio,
    )
