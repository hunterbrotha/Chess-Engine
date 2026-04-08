# Chess Engine — ~1200 ELO with Stockfish Learning

A Python chess engine that learns from Stockfish via imitation learning and
self-play reinforcement learning, then plays against you through a Pygame GUI.

---

## Project structure

```
chess_engine/
├── model.py              # Neural network (PyTorch) + board encoding
├── stockfish_teacher.py  # Stockfish wrapper for move suggestions & evaluation
├── trainer.py            # Training loop (imitation + RL combined)
├── engine.py             # Move selector used during live play
├── gui.py                # Pygame GUI — main entry point
└── requirements.txt
```

---

## 1. Prerequisites

### Python packages
```bash
pip install -r requirements.txt
```

### Stockfish binary
The engine needs the Stockfish binary installed separately:

| Platform | Command |
|----------|---------|
| Ubuntu/Debian | `sudo apt install stockfish` |
| macOS | `brew install stockfish` |
| Windows | Download from https://stockfishchess.org/download/ and add to PATH |

---

## 2. Train before playing (recommended)

Training generates games, learns from them, and saves a `model.pt` checkpoint.

```bash
# Quick start — 50 games, 3 cycles (~5–15 min on CPU)
python trainer.py

# More games = stronger engine
python trainer.py --games 100 --cycles 5

# Bootstrap from your own PGN collection first
python trainer.py --pgn my_games.pgn --games 50 --cycles 3

# All options
python trainer.py --help
```

Training options:
- `--games N`   — games collected per cycle (default 50)
- `--cycles N`  — how many train cycles to run (default 3)
- `--epochs N`  — gradient epochs per cycle (default 5)
- `--pgn PATH`  — load a PGN file to bootstrap from
- `--imitation-ratio F` — fraction of games from Stockfish (default 0.5)

You can re-run training as many times as you like; each run resumes from the
last saved checkpoint (`model.pt`).

---

## 3. Play

```bash
# Play as White (default)
python gui.py

# Play as Black
python gui.py --black
```

### In-game controls

| Key / Action | Effect |
|---|---|
| Click piece | Highlights legal moves (green dots) |
| Click green dot | Makes the move |
| **R** | New game |
| **U** | Undo last two moves |
| **T** | Run a quick training cycle (5 games) in the background |
| Flip Board button | View from other side |
| **Q / Escape** | Quit |

---

## 4. How it learns

### Imitation learning
The engine plays games where Stockfish chooses every move. Each position is
labeled with Stockfish's evaluation, and the network is trained to predict
those moves. This is fast and gives the engine a strong baseline opening
repertoire and tactical pattern recognition.

### Reinforcement (self-play) learning
The engine plays against itself, sampling moves from its own policy. Stockfish
then scores each resulting position. The network learns to prefer moves that
lead to better-evaluated positions. Over many cycles the engine gradually
improves beyond pure imitation.

### Why ~1200 ELO?
- Stockfish is limited to ~1320 ELO for training data generation
- `temperature=1.8` in the move selector adds randomness, preventing the engine
  from finding the "perfect" move every time
- `top_k=5` limits choices to the top 5 moves, avoiding catastrophic blunders
  while keeping human-like variety

To make the engine stronger: lower `temperature` in `engine.py` and train with
more games. To make it weaker: raise `temperature`.

---

## 5. Tips

- **First run without training** — the engine will play random legal moves
  until you train it. Run `trainer.py` first.
- **GPU** — if you have a CUDA GPU, training will automatically use it.
- **PGN files** — you can feed the trainer PGNs from Lichess or Chess.com
  exports for a personalized opening book.
- **Model is saved after each cycle** — you can interrupt training with
  Ctrl+C safely; progress is not lost.
