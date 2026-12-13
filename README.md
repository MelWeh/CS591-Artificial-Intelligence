
# CS 591 — Programming Projects

The three programming projects for CS 591, all in Python. Each one lives in its own folder with its own README, which covers setup, how to run it and what it produces.

**Team:** Melissa W. · Hasibur R.

| Project | Folder | What it does | Extra setup |
| --- | --- | --- | --- |
| 1. Maze Search | [`p1-maze-search/`](p1-maze-search/) | BFS and A* with three heuristics, guiding a Pacman-style agent through mazes to one dot (Part 1) or every dot (Part 2). | None (standard library only) |
| 2. Breakthrough | [`p2-breakthrough-game/`](p2-breakthrough-game/) | Minimax and alpha-beta agents for the board game Breakthrough, with four evaluation functions and a pygame interface for playing against the computer. Bonus: two rule variants, a greedy bot, and iterative deepening with a transposition table. | `pygame-ce` (only for the GUI) |
| 3. SGD & Neural Network | [`p3-neural-networks/`](p3-neural-networks/) | Part 1: Gradient Descent and mini-batch SGD written in NumPy to fit polynomial curves. Part 2: a 1D CNN in TensorFlow that detects five heart conditions from raw 12-lead ECGs (PTB-XL), plus an optimizer comparison. | TensorFlow, and the PTB-XL dataset (1.7 GB download, not included) |

## Getting started

You need Python. Projects 1 and 2 run on 3.10 or newer. Project 3 needs Python 3.11 or 3.12 for TensorFlow.

Each project is run from its own folder. For example, in a PowerShell terminal from the repo root:

```powershell
cd p1-maze-search
python run.py
```

Projects 2 and 3 use their own virtual environment, created inside the project folder:

```powershell
cd p3-neural-networks
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. See each project's README for the exact commands.

## Repository layout

```text
CS591/
├── README.md               this file
├── .gitignore
├── p1-maze-search/         Project 1
├── p2-breakthrough-game/   Project 2
└── p3-neural-networks/     Project 3
```

## Not in the repository

- **Virtual environments** (`.venv/`): recreate them with the setup commands above.
- **The PTB-XL dataset and its cache** (`p3-neural-networks/data/`): see that project's README for the download steps.
- **Python caches** (`__pycache__/`).

These are listed in `.gitignore`.
