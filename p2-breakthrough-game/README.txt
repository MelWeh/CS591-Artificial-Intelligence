CS 591 Programming Project 2 - Breakthrough
===========================================
Team: Melissa Weitekamp, Hasibur Rahman

Minimax and alpha-beta agents for the two-player game Breakthrough, with four
evaluation functions, two rule variants (bonus), a greedy depth-1 bot (bonus),
iterative deepening + transposition table (bonus), and a pygame interface for
playing against the computer (bonus).


1. SOFTWARE ENVIRONMENT
-----------------------
- OS tested:      Windows 11 (also runs on macOS / Linux)
- Python:         tested on 3.15.2 (any version from 3.10 to 3.15 should work)
- Library:        pygame-ce, the community edition of pygame (only needed for
                  the GUI; the experiment scripts use the standard library
                  only). The code imports it as "import pygame".

Install (PowerShell, from the project folder):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

If PowerShell refuses to run Activate.ps1, run this once and try again:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Do not install the original "pygame" package as well: it has no install for
Python 3.15, and having both installed can conflict. If "No module named
pygame" appears, check that the terminal shows (.venv) and run
python -m pip install pygame-ce


2. FILES
--------
model.py              Board state, legal moves, captures, win rules for all
                      variants, and every evaluation function.
minimax_agent.py      Depth-limited minimax (no pruning).
alpha_beta_agent.py   AlphaBetaAgent: alpha-beta with move ordering
                      (win > capture > advance).
                      AlphaBetaIDAgent (BONUS): iterative deepening +
                      transposition table, optional time limit per move.
greedy_agent.py       BONUS: depth-1 greedy bot.
run_matchups.py       Headless runner: plays the matchups and writes the
                      statistics used in the report (no pygame needed).
bench_engines.py      BONUS: benchmark of plain alpha-beta vs iterative
                      deepening vs ID + transposition table.
breakthroughgame.py   GUI, 8x8 board, human vs AI or AI vs AI.
breakthroughgame_extend.py  GUI, 5x10 board (long-board variant).
src/                  Images used by the GUIs (must stay next to the .py files).
results/              CSV and text output from run_matchups.py.
human_vs_ai_log.csv   One row per finished human-vs-AI game (written by the GUI).
requirements.txt      Python packages to install (pygame).
.vscode/launch.json   VS Code run configuration (runs from the project folder).


3. EVALUATION FUNCTIONS (function ids used in the code)
-------------------------------------------------------
1  Offensive Heuristic 1   2 * (30 - opponent_pieces) + random()
2  Defensive Heuristic 1   2 * own_pieces + random()
3  Offensive Heuristic 2   4*own_progress + 10*captured - 2*enemy_progress
                           - 5*lost - 3*enemy_farthest^2
4  Defensive Heuristic 2   8*own_pieces + 15*vertical_pairs - 3*enemy_progress
5  Offensive, long board   used for the 5x10 variant
6  Defensive, long board   used for the 5x10 variant
7  Offensive, 3 workers    used for the 3-workers-to-base variant
8  Defensive, 3 workers    used for the 3-workers-to-base variant

Wins and losses: any finished position scores +1,000,000 (win) or
-1,000,000 (loss) for every function. The functions above are only used at
the depth limit.

In the variants, run_matchups.py keeps the same matchup numbers and swaps
Offensive 2 / Defensive 2 for that variant's own functions
(three: 7 and 8, long: 5 and 6).


4. SEARCH SETTINGS
------------------
- Minimax depth:     3 (default)
- Alpha-beta depth:  5 on the 8x8 board (default)
- "Nodes expanded" = every child position generated during the search,
  counted the same way in minimax, alpha-beta and greedy.
- Colours: Black is at the top and moves first. In each matchup the first
  agent listed plays Black.


5. RUNNING THE EXPERIMENTS (no GUI)
-----------------------------------
Output always goes inside this project folder: a relative --outdir such as
results\standard is placed next to the .py files, whichever folder the
terminal is in. Use a separate --outdir for each command, otherwise the next
run overwrites games.csv, summary.csv and boards.txt in that folder.

The commands below assume the terminal is in the project folder. From
anywhere else, give the script's path instead, e.g.
python p2\run_matchups.py ...

Matchups 1-6, standard rules, 5 games each (noise study), both colours:

    python run_matchups.py --runs 5 --seed 1 --swap --outdir results\standard

One matchup only, e.g. matchup 3:

    python run_matchups.py --matchups 3 --outdir results\m3

BONUS - 3 workers to base, matchups 2 and 3:

    python run_matchups.py --variant three --matchups 2 3 --runs 3 --outdir results\three

BONUS - long 5x10 board, matchups 2 and 3:

    python run_matchups.py --variant long --matchups 2 3 --runs 3 --outdir results\long

BONUS - greedy bot vs minimax / alpha-beta:

    python run_matchups.py --extra greedy --only-extra --swap --outdir results\greedy

BONUS - plain alpha-beta vs iterative deepening + transposition table:

    python run_matchups.py --extra engines --only-extra --outdir results\engines
    python bench_engines.py          # also saves results\bench.txt

Other options: --mm-depth N, --ab-depth N, --time-limit SECONDS (for the
iterative-deepening engine), --verbose (prints every move).

Output in each --outdir:
    games.csv    one row per game: winner, total moves, nodes, moves and time
                 per player, workers captured by each player   (items B, C, D)
    summary.csv  averages per matchup over all runs
    boards.txt   final board of every game (B = black, W = white, . = empty)
                 and the winner                                  (item A)

Time per move on our machine: about 0.3-0.9 s for alpha-beta at depth 5, so
one game of a matchup takes roughly 30-60 seconds.


6. RUNNING THE GRAPHICAL INTERFACE
----------------------------------
From the project folder:

    python breakthroughgame.py            # 8x8 board
    python breakthroughgame_extend.py     # 5x10 board

The GUIs find their images in the src folder next to the .py files, and save
human_vs_ai_log.csv there too, whichever folder the terminal is in. In VS
Code, open the file and use "Run Python File".

8x8 GUI controls
    Mouse: click one of your pieces, then click a highlighted square.
    Right-hand buttons (top to bottom):
        Reset     start a new game
        Computer  the AI makes one move for the side to move
        Auto      AI plays both sides until the game ends (same settings)
    Keys (only before the first move of a game, or after it ends):
        A        AI on/off (the AI answers automatically after your move)
        S        switch which side the AI plays (default: AI = White)
        M        switch search: minimax / alpha-beta
        1 2 3 4  evaluation: Offensive 1, Defensive 1, Offensive 2, Defensive 2
        + / -    search depth (1-7; minimax is capped at 4)
    The panel under the buttons shows the current settings. When a game with
    the AI turned on ends, one line is added to human_vs_ai_log.csv.

5x10 GUI
    Same mouse controls and buttons. Auto plays alpha-beta depth 4,
    Black = defensive long-board function, White = offensive long-board
    function. Computer plays one alpha-beta move with Offensive 1.


7. BONUS WORK INCLUDED (see report for results)
-----------------------------------------------
- 3 workers to base variant          (report section <n>)
- Long 5x10 board variant            (report section <n>)
- Play against the computer, GUI     (report section <n>)
- Iterative deepening + transposition table  (report section <n>)
- Greedy depth-1 bot vs minimax      (report section <n>)


8. REFERENCES
-------------
- Russell & Norvig, Artificial Intelligence: A Modern Approach, 4th ed.,
  Fig. 5.7 (alpha-beta search).
- aima-python, games4e.py.
- Breakthrough (board game), Wikipedia.
- Reference package BreakthroughGame-master provided with the assignment;
  used as a starting point for the GUI and board model.
