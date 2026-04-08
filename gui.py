"""
gui.py — Pygame chess interface.

Controls
--------
  Click a piece → highlights legal squares (green dots)
  Click a highlighted square → makes the move
  R → reset board
  U → undo last two moves (human + engine)
  Q / Escape → quit
  T → run a quick training cycle in the background (5 games)
"""

import sys
import threading
import pygame
import chess

from engine import ChessEngine
from trainer import run_training

# ── Constants ──────────────────────────────────────────────────────────────────
SQUARE_SIZE  = 80
BOARD_SIZE   = SQUARE_SIZE * 8
SIDEBAR_W    = 260
WIN_W        = BOARD_SIZE + SIDEBAR_W
WIN_H        = BOARD_SIZE

FPS          = 60

# Colours (RGB)
C_LIGHT      = (240, 217, 181)
C_DARK       = (181, 136,  99)
C_SELECTED   = (186, 202,  68)
C_LEGAL      = ( 20, 160,  20)
C_CHECK      = (220,  60,  60)
C_SIDEBAR    = ( 30,  30,  35)
C_TEXT       = (220, 220, 220)
C_TEXT_DIM   = (140, 140, 140)
C_BTN        = ( 60,  60,  75)
C_BTN_HOV    = ( 80,  80, 100)
C_ACCENT     = ( 97, 173, 253)
C_WIN_BG     = ( 20,  20,  25)

UNICODE_PIECES = {
    (chess.KING,   chess.WHITE): "♔",
    (chess.QUEEN,  chess.WHITE): "♕",
    (chess.ROOK,   chess.WHITE): "♖",
    (chess.BISHOP, chess.WHITE): "♗",
    (chess.KNIGHT, chess.WHITE): "♘",
    (chess.PAWN,   chess.WHITE): "♙",
    (chess.KING,   chess.BLACK): "♚",
    (chess.QUEEN,  chess.BLACK): "♛",
    (chess.ROOK,   chess.BLACK): "♜",
    (chess.BISHOP, chess.BLACK): "♝",
    (chess.KNIGHT, chess.BLACK): "♞",
    (chess.PAWN,   chess.BLACK): "♟",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def sq_to_px(square: int, flipped: bool = False):
    """Return top-left pixel (x, y) for a square."""
    col = chess.square_file(square)
    row = chess.square_rank(square)
    if flipped:
        col = 7 - col
        row = 7 - row
    else:
        row = 7 - row
    return col * SQUARE_SIZE, row * SQUARE_SIZE


def px_to_sq(x: int, y: int, flipped: bool = False) -> int | None:
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        return None
    col = x // SQUARE_SIZE
    row = y // SQUARE_SIZE
    if flipped:
        col = 7 - col
        row = 7 - row
    else:
        row = 7 - row
    return chess.square(col, row)


def draw_text(surface, text: str, font, color, x: int, y: int, center: bool = False):
    surf = font.render(text, True, color)
    if center:
        x -= surf.get_width() // 2
    surface.blit(surf, (x, y))


class Button:
    def __init__(self, rect, label: str, font):
        self.rect  = pygame.Rect(rect)
        self.label = label
        self.font  = font

    def draw(self, surface, mouse_pos):
        hovered = self.rect.collidepoint(mouse_pos)
        pygame.draw.rect(surface, C_BTN_HOV if hovered else C_BTN, self.rect, border_radius=6)
        pygame.draw.rect(surface, C_ACCENT, self.rect, 1, border_radius=6)
        surf = self.font.render(self.label, True, C_TEXT)
        surface.blit(surf, (
            self.rect.centerx - surf.get_width() // 2,
            self.rect.centery - surf.get_height() // 2,
        ))

    def is_clicked(self, event) -> bool:
        return (event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and self.rect.collidepoint(event.pos))


# ── Main game class ────────────────────────────────────────────────────────────

class ChessGUI:
    def __init__(self, human_color: chess.Color = chess.WHITE):
        pygame.init()
        self.screen  = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Chess Engine — ~1200 ELO")
        self.clock   = pygame.time.Clock()

        # Fonts — fall back gracefully if system font unavailable
        try:
            self.font_piece  = pygame.font.SysFont("Segoe UI Symbol", 56)
            self.font_ui     = pygame.font.SysFont("Segoe UI", 18)
            self.font_small  = pygame.font.SysFont("Segoe UI", 14)
            self.font_big    = pygame.font.SysFont("Segoe UI", 22, bold=True)
        except Exception:
            self.font_piece  = pygame.font.Font(None, 60)
            self.font_ui     = pygame.font.Font(None, 22)
            self.font_small  = pygame.font.Font(None, 18)
            self.font_big    = pygame.font.Font(None, 26)

        self.human_color = human_color
        self.flipped     = (human_color == chess.BLACK)

        self.board        = chess.Board()
        self.engine       = ChessEngine(temperature=1.8, top_k=5)
        self.selected_sq  = None
        self.legal_targets: list[int] = []
        self.status_msg   = "Your move."
        self.move_history: list[str] = []
        self.training     = False
        self.eval_bar     = 0.0   # [-1, 1]

        bx = BOARD_SIZE + 16
        self.btn_reset  = Button((bx, 320, 228, 38), "New Game  [R]",  self.font_ui)
        self.btn_undo   = Button((bx, 368, 228, 38), "Undo Move  [U]", self.font_ui)
        self.btn_train  = Button((bx, 416, 228, 38), "Train (5 games)  [T]", self.font_ui)
        self.btn_flip   = Button((bx, 464, 228, 38), "Flip Board",     self.font_ui)

    # ── Engine thread ──────────────────────────────────────────────────────────

    def _engine_move_thread(self):
        try:
            move = self.engine.select_move(self.board)
            san  = self.board.san(move)
            self.board.push(move)
            self.move_history.append(f"Engine: {san}")
            self._update_eval()
            if self.board.is_game_over(claim_draw=True):
                self.status_msg = self._game_over_msg()
            else:
                self.status_msg = "Your move."
        except Exception as e:
            self.status_msg = f"Engine error: {e}"

    def _engine_move(self):
        self.status_msg = "Engine thinking…"
        t = threading.Thread(target=self._engine_move_thread, daemon=True)
        t.start()

    def _update_eval(self):
        try:
            self.eval_bar = self.engine.evaluate_position(self.board)
        except Exception:
            self.eval_bar = 0.0

    # ── Training thread ────────────────────────────────────────────────────────

    def _train_thread(self):
        self.status_msg = "Training… (5 games, 1 cycle)"
        try:
            run_training(games_per_cycle=5, cycles=1, epochs_per_cycle=3,
                         imitation_ratio=0.6)
            # Reload weights
            import torch
            from pathlib import Path
            from model import ChessNet
            cp = Path("model.pt")
            if cp.exists():
                self.engine.net.load_state_dict(torch.load(cp, map_location="cpu"))
                self.engine.net.eval()
            self.status_msg = "Training done! Model updated."
        except Exception as e:
            self.status_msg = f"Training error: {e}"
        finally:
            self.training = False

    def _start_training(self):
        if self.training:
            return
        self.training = True
        t = threading.Thread(target=self._train_thread, daemon=True)
        t.start()

    # ── Input handling ─────────────────────────────────────────────────────────

    def _handle_board_click(self, mx: int, my: int):
        if self.board.turn != self.human_color:
            return
        if self.board.is_game_over(claim_draw=True):
            return

        sq = px_to_sq(mx, my, self.flipped)
        if sq is None:
            return

        if self.selected_sq is None:
            piece = self.board.piece_at(sq)
            if piece and piece.color == self.human_color:
                self.selected_sq   = sq
                self.legal_targets = [
                    m.to_square for m in self.board.legal_moves
                    if m.from_square == sq
                ]
        else:
            if sq in self.legal_targets:
                # Promotion — always promote to queen
                move = chess.Move(self.selected_sq, sq)
                promo = chess.Move(self.selected_sq, sq,
                                   promotion=chess.QUEEN)
                chosen = promo if promo in self.board.legal_moves else move
                san = self.board.san(chosen)
                self.board.push(chosen)
                self.move_history.append(f"You:    {san}")
                self._update_eval()
                self.selected_sq   = None
                self.legal_targets = []
                if self.board.is_game_over(claim_draw=True):
                    self.status_msg = self._game_over_msg()
                else:
                    self._engine_move()
            else:
                # Re-select
                self.selected_sq   = None
                self.legal_targets = []
                piece = self.board.piece_at(sq)
                if piece and piece.color == self.human_color:
                    self.selected_sq   = sq
                    self.legal_targets = [
                        m.to_square for m in self.board.legal_moves
                        if m.from_square == sq
                    ]

    def _game_over_msg(self) -> str:
        outcome = self.board.outcome()
        if outcome is None:
            return "Draw (claimed)."
        if outcome.winner is None:
            return f"Draw — {outcome.termination.name}."
        winner = "You win!" if outcome.winner == self.human_color else "Engine wins."
        return f"{winner} ({outcome.termination.name})"

    def _reset(self):
        self.board        = chess.Board()
        self.selected_sq  = None
        self.legal_targets = []
        self.move_history = []
        self.eval_bar     = 0.0
        self.status_msg   = "Your move."

    def _undo(self):
        # Undo two half-moves (engine + human)
        for _ in range(2):
            if self.board.move_stack:
                self.board.pop()
                if self.move_history:
                    self.move_history.pop()
        self.selected_sq   = None
        self.legal_targets = []
        self._update_eval()
        self.status_msg = "Move undone. Your turn."

    # ── Drawing ────────────────────────────────────────────────────────────────

    def _draw_board(self):
        in_check_sq = None
        if self.board.is_check():
            in_check_sq = self.board.king(self.board.turn)

        for sq in chess.SQUARES:
            x, y  = sq_to_px(sq, self.flipped)
            col   = chess.square_file(sq)
            row   = chess.square_rank(sq)
            light = (col + row) % 2 == 0

            if sq == in_check_sq:
                color = C_CHECK
            elif sq == self.selected_sq:
                color = C_SELECTED
            else:
                color = C_LIGHT if light else C_DARK

            pygame.draw.rect(self.screen, color, (x, y, SQUARE_SIZE, SQUARE_SIZE))

            # Legal move dots
            if sq in self.legal_targets:
                cx, cy = x + SQUARE_SIZE // 2, y + SQUARE_SIZE // 2
                pygame.draw.circle(self.screen, C_LEGAL, (cx, cy), 10)

            # Piece
            piece = self.board.piece_at(sq)
            if piece:
                glyph = UNICODE_PIECES.get((piece.piece_type, piece.color), "?")
                surf  = self.font_piece.render(glyph, True,
                                               (255, 255, 255) if piece.color == chess.WHITE
                                               else (20, 20, 20))
                self.screen.blit(surf, (x + SQUARE_SIZE // 2 - surf.get_width() // 2,
                                        y + SQUARE_SIZE // 2 - surf.get_height() // 2))

        # Rank / file labels
        files = "abcdefgh"
        ranks = "12345678"
        for i in range(8):
            col = i if not self.flipped else 7 - i
            row = i if not self.flipped else 7 - i
            draw_text(self.screen, files[col], self.font_small, C_TEXT_DIM,
                      col * SQUARE_SIZE + 2, 7 * SQUARE_SIZE + 62)
            draw_text(self.screen, ranks[i if not self.flipped else 7-i],
                      self.font_small, C_TEXT_DIM,
                      2, (7 - i) * SQUARE_SIZE + 2)

    def _draw_eval_bar(self):
        """Vertical bar on left edge of sidebar showing engine eval."""
        bx = BOARD_SIZE + 8
        bar_h = 200
        bar_y = 90
        pygame.draw.rect(self.screen, (60, 60, 65),  (bx, bar_y, 12, bar_h), border_radius=4)
        # White portion grows from top for positive eval
        clamped = max(-1.0, min(1.0, self.eval_bar))
        white_h = int((0.5 + clamped * 0.5) * bar_h)
        pygame.draw.rect(self.screen, (200, 200, 200),
                         (bx, bar_y + bar_h - white_h, 12, white_h), border_radius=4)

    def _draw_sidebar(self):
        sx = BOARD_SIZE
        pygame.draw.rect(self.screen, C_SIDEBAR, (sx, 0, SIDEBAR_W, WIN_H))

        # Title
        draw_text(self.screen, "Chess Engine", self.font_big, C_ACCENT, sx + 16, 14)
        draw_text(self.screen, "~1200 ELO", self.font_small, C_TEXT_DIM, sx + 16, 42)

        # Eval bar
        self._draw_eval_bar()
        eval_pct = int((0.5 + max(-1.0, min(1.0, self.eval_bar)) * 0.5) * 100)
        draw_text(self.screen, f"Eval: {eval_pct}% W", self.font_small, C_TEXT_DIM,
                  sx + 28, 94)

        # Turn
        turn_str = ("Your turn" if self.board.turn == self.human_color else "Engine's turn")
        draw_text(self.screen, turn_str, self.font_ui, C_TEXT, sx + 16, 170)

        # Status
        msg = self.status_msg
        if len(msg) > 30:
            # simple word-wrap
            words = msg.split()
            line, lines = "", []
            for w in words:
                if len(line) + len(w) + 1 > 30:
                    lines.append(line)
                    line = w
                else:
                    line = (line + " " + w).strip()
            lines.append(line)
            for i, l in enumerate(lines):
                draw_text(self.screen, l, self.font_small, C_TEXT, sx + 16, 200 + i * 18)
        else:
            draw_text(self.screen, msg, self.font_small, C_TEXT, sx + 16, 200)

        # Move history (last 6 moves)
        draw_text(self.screen, "Move history", self.font_small, C_TEXT_DIM, sx + 16, 240)
        for i, entry in enumerate(self.move_history[-6:]):
            draw_text(self.screen, entry, self.font_small, C_TEXT_DIM, sx + 16, 258 + i * 16)

        # Buttons
        mouse = pygame.mouse.get_pos()
        for btn in [self.btn_reset, self.btn_undo, self.btn_train, self.btn_flip]:
            btn.draw(self.screen, mouse)

        # Training indicator
        if self.training:
            draw_text(self.screen, "⟳ Training in background…",
                      self.font_small, C_ACCENT, sx + 16, 520)

        # Key hint
        hints = "[R] Reset  [U] Undo  [T] Train  [Q] Quit"
        draw_text(self.screen, hints, self.font_small, C_TEXT_DIM, sx + 16, WIN_H - 24)

    # ── Main loop ──────────────────────────────────────────────────────────────

    def run(self):
        # If engine plays first (human is Black)
        if self.board.turn != self.human_color:
            self._engine_move()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_r:
                        self._reset()
                    elif event.key == pygame.K_u:
                        self._undo()
                    elif event.key == pygame.K_t:
                        self._start_training()

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if mx < BOARD_SIZE:
                        self._handle_board_click(mx, my)
                    else:
                        if self.btn_reset.is_clicked(event):
                            self._reset()
                        elif self.btn_undo.is_clicked(event):
                            self._undo()
                        elif self.btn_train.is_clicked(event):
                            self._start_training()
                        elif self.btn_flip.is_clicked(event):
                            self.flipped = not self.flipped

            self.screen.fill(C_WIN_BG)
            self._draw_board()
            self._draw_sidebar()
            pygame.display.flip()
            self.clock.tick(FPS)

        pygame.quit()
        sys.exit()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Play against the chess engine")
    parser.add_argument("--black", action="store_true", help="Play as Black")
    args = parser.parse_args()
    color = chess.BLACK if args.black else chess.WHITE
    ChessGUI(human_color=color).run()
