# Chess Screen Assistant

Local Windows desktop chess assistant that watches an 8x8 board region on your screen, tracks every move with `python-chess`, and calculates the best reply in real time using **Stockfish** (UCI).

Designed for local practice, bot analysis, and single-monitor setups with a compact always-on-top **Mini HUD** mode.

## Key Features

- **Real-time 8x8 Screen Tracking (`mss` + `OpenCV` + `NumPy`)**
  - Visual move matching against `board.legal_moves` with 2-frame stability confirmation.
  - 64-square structural occupancy verification (`Sobel` edge energy) to prevent piece confusion and highlight false positives.
  - Automatic 2-ply detection for instant bot replies (player move + immediate reply).
- **Non-blocking Stockfish UCI Engine**
  - Dedicated background worker thread (`SimpleEngine.popen_uci`) with zero UI freezes.
  - Displays best move in SAN + UCI (`Nf3` / `g1f3`), evaluation (`+0.45`, `-1.20`, `M3`), vertical evaluation bar, depth, and principal variation (PV).
  - Visual 8x8 board with White/Black flip, highlighted source/target squares, and directional best-move arrow.
- **Single-Monitor Mini HUD Mode**
  - Collapse the full window into a compact, draggable, always-on-top floating widget showing the best move, evaluation, status, live `64/64` sync badge, and quick `Start / Pause`, `Sync`, and `Expand` buttons.
- **One-Click Live Sync & PGN / FEN Recovery**
  - **Sync with screen** auto-recovers 1-2 missed moves or fixes a misread last move.
  - **Move / FEN / PGN** dialog accepts a single move, a FEN string, or a full copied move list / PGN.
- **Multi-Language UI**
  - Instant live switching between **Russian (`RU`)**, **English (`EN`)**, and **Polish (`PL`)**.
- **Standalone Windows `.exe` Build**
  - One-command PyInstaller script (`build_exe.ps1`) to create a double-clickable Windows desktop app with Desktop and Start Menu shortcuts.

## Architecture

| Module | Responsibility |
| --- | --- |
| `main.py` | Entry point, Windows DPI awareness, dependency check, logging, and error handling |
| `config.py` | `config.json` persistence, validation, Stockfish auto-discovery, frozen `.exe` path support |
| `i18n.py` | Multi-language translation tables (`ru`, `en`, `pl`) |
| `screen_capture.py` | Thread-safe `mss` screen capture, 8x8 diff & occupancy matrices, fullscreen 8x8 grid region selector |
| `board_tracker.py` | `python-chess` state tracker, 1-ply/2-ply matching, 64-square occupancy verification, auto-recovery, PGN parser |
| `engine_worker.py` | Background Stockfish UCI worker thread (no console window flash on Windows) |
| `ui_app.py` | Dark-theme `tkinter`/`ttk` desktop UI, 8x8 canvas with move arrows, and always-on-top Mini HUD |

## Quick Start (Windows)

### 1. Clone and install dependencies

```powershell
git clone https://github.com/<your-username>/chess-screen-assistant.git
cd chess-screen-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Get Stockfish

1. Download the official Windows build from https://stockfishchess.org/download/
2. Extract `stockfish*.exe` into the project folder, or select it inside the app via **Select stockfish.exe...**.

### 3. Run from source

```powershell
python main.py
```

### 4. Build standalone Windows `.exe` + Desktop Shortcut

```powershell
pip install pyinstaller
.\build_exe.ps1 -CreateShortcuts
```

This builds `dist\ChessScreenAssistant\ChessScreenAssistant.exe` and creates **Chess Screen Assistant** shortcuts on your Desktop and in the Windows Start Menu.

## Usage Guide

1. Open a chess board on your screen (for example, local practice or bot games).
2. Choose your color (**White** or **Black**) at the bottom of the board.
3. Click **Select board area** and drag the dashed 8x8 grid cleanly over the board (or set exact pixel coordinates via **Area coordinates**).
4. Click **Start**.
5. For single-monitor play, click **Mini HUD** to switch to the compact always-on-top floating window.
6. If the board ever goes out of sync, click **Sync with screen** or paste the recorded move list in **Move / FEN / PGN**.

## License

MIT License. See [LICENSE](LICENSE).
