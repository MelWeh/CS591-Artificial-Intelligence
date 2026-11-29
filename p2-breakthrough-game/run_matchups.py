"""
Headless tournament runner for CS 591 Breakthrough (no pygame needed).

Usage examples
  python run_matchups.py                              # standard rules, all 6 matchups, 1 game each
  python run_matchups.py --runs 5 --seed 1            # 5 games each (noise study)
  python run_matchups.py --variant three --matchups 2 3 --runs 3     # BONUS: 3 workers to base
  python run_matchups.py --variant long  --matchups 2 3 --runs 3     # BONUS: 5x10 board
  python run_matchups.py --extra greedy               # BONUS: greedy depth-1 bot vs minimax / alpha-beta
  python run_matchups.py --extra engines              # BONUS: plain alpha-beta vs iterative deepening + TT
  python run_matchups.py --swap                       # also play every matchup with colours swapped

Heuristic ids:  1 = Offensive 1   2 = Defensive 1   3 = Offensive 2   4 = Defensive 2
In the extended variants the matchup table is unchanged but "Offensive 2" / "Defensive 2" are replaced
by the variant's own evaluation functions:
   standard: 3, 4          three (3 workers to base): 7, 8          long (5x10 board): 5, 6
Colours: the first player listed in a matchup is BLACK (top, moves first), the second is WHITE.
Outputs (in --outdir, relative to this project folder): games.csv (one row per game), summary.csv, boards.txt
"""
import argparse, copy, csv, os, random, statistics, time

from model import initial_boardmatrix, make_state
from minimax_agent import MinimaxAgent
from alpha_beta_agent import AlphaBetaAgent, AlphaBetaIDAgent
from greedy_agent import GreedyAgent

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))   # folder holding this file

HNAME = {1: "Offensive1", 2: "Defensive1", 3: "Offensive2", 4: "Defensive2",
         5: "OffensiveLong", 6: "DefensiveLong", 7: "Offensive3W", 8: "Defensive3W"}

VARIANTS = {   # board factory, workers to win, id mapping for "Offensive 2" / "Defensive 2"
    "standard": dict(k=1, map={1: 1, 2: 2, 3: 3, 4: 4}),
    "three":    dict(k=3, map={1: 1, 2: 2, 3: 7, 4: 8}),
    "long":     dict(k=1, map={1: 1, 2: 2, 3: 5, 4: 6}),
}


def start_board(variant):
    if variant == "long":
        return [[1] * 10, [1] * 10, [0] * 10, [2] * 10, [2] * 10]
    return copy.deepcopy(initial_boardmatrix)


# (search, heuristic) for black, white
MATCHUPS = {
    1: (("minimax", 1), ("alphabeta", 1)),
    2: (("alphabeta", 3), ("alphabeta", 2)),
    3: (("alphabeta", 4), ("alphabeta", 1)),
    4: (("alphabeta", 3), ("alphabeta", 1)),
    5: (("alphabeta", 4), ("alphabeta", 2)),
    6: (("alphabeta", 3), ("alphabeta", 4)),
}
EXTRA = {
    "greedy": {
        "G1": (("greedy", 3), ("minimax", 3)),      # greedy O2 vs minimax O2
        "G2": (("greedy", 3), ("alphabeta", 3)),    # greedy O2 vs alpha-beta O2
        "G3": (("greedy", 4), ("minimax", 4)),      # greedy D2 vs minimax D2
        "G4": (("greedy", 3), ("greedy", 4)),       # greedy offence vs greedy defence
    },
    "engines": {
        "E1": (("alphabeta", 3), ("abid", 3)),      # plain alpha-beta vs ID + transposition table
        "E2": (("alphabeta", 4), ("abid", 4)),
    },
}


def fname(player, fmap):
    return f"{player[0]}({HNAME[fmap[player[1]]]})"


def choose(player, state, fmap, k, mm_depth, ab_depth, time_limit):
    """Return (new_state, nodes_expanded) for the side to move."""
    kind, h = player
    f = fmap[h]
    m, t = state.getMatrix(), state.turn
    if kind == "minimax":
        new, nodes, _ = MinimaxAgent(m, t, mm_depth, f, workers_to_win=k).minimax_decision()
    elif kind == "alphabeta":
        new, nodes, _ = AlphaBetaAgent(m, t, ab_depth, f, workers_to_win=k).alpha_beta_decision()
    elif kind == "abid":
        new, nodes, _ = AlphaBetaIDAgent(m, t, ab_depth, f, workers_to_win=k,
                                         time_limit=time_limit).alpha_beta_decision()
    else:
        new, nodes, _ = GreedyAgent(m, t, f, workers_to_win=k).greedy_decision()
    return new, nodes


def board_str(state):
    sym = {0: ".", 1: "B", 2: "W"}
    return "\n".join(" ".join(sym[c] for c in row) for row in state.getMatrix())


def play(black, white, variant, mm_depth, ab_depth, time_limit, max_moves=500, verbose=False):
    cfg = VARIANTS[variant]
    fmap, k = cfg["map"], cfg["k"]
    state = make_state(start_board(variant), 1, 0, k)
    start_pieces = state.start_pieces
    players = {1: black, 2: white}
    st = {t: dict(nodes=0, time=0.0, moves=0) for t in (1, 2)}
    winner = 0
    for _ in range(max_moves):
        g = state.isgoalstate()
        if g:
            winner = g
            break
        t = state.turn
        if not state.available_actions():                    # no legal move -> loses
            winner = 3 - t
            break
        t0 = time.perf_counter()
        state, nodes = choose(players[t], state, fmap, k, mm_depth, ab_depth, time_limit)
        st[t]["time"] += time.perf_counter() - t0
        st[t]["nodes"] += nodes
        st[t]["moves"] += 1
        if verbose:
            print(f"move {st[1]['moves'] + st[2]['moves']:3d} P{t}  B={state.black_num} W={state.white_num}")
    else:
        winner = state.isgoalstate()                         # 0 => move cap reached: draw
    return dict(
        winner=winner, board=board_str(state),
        black_nodes=st[1]["nodes"], white_nodes=st[2]["nodes"],
        black_moves=st[1]["moves"], white_moves=st[2]["moves"],
        black_time=st[1]["time"], white_time=st[2]["time"],
        black_captures=start_pieces - state.white_num,       # enemy pieces black captured
        white_captures=start_pieces - state.black_num,
        black_left=state.black_num, white_left=state.white_num,
        total_moves=st[1]["moves"] + st[2]["moves"],
        black=fname(black, fmap), white=fname(white, fmap), variant=variant,
    )


def avg(a, b):
    return a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="standard")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--matchups", type=int, nargs="*", default=list(MATCHUPS))
    ap.add_argument("--mm-depth", type=int, default=3)
    ap.add_argument("--ab-depth", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=None,
                    help="seconds per move for the iterative-deepening engine (default: none)")
    ap.add_argument("--swap", action="store_true", help="also play with colours swapped")
    ap.add_argument("--extra", choices=list(EXTRA), default=None)
    ap.add_argument("--only-extra", action="store_true", help="with --extra: skip the numbered matchups")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outdir", default="results",
                    help="output folder; a relative path is placed inside this project folder")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.seed is not None:
        random.seed(a.seed)
    # A relative --outdir (e.g. results\\standard) is resolved against the folder this
    # script lives in, not the terminal's current folder, so the output always lands
    # next to the project files wherever the command is run from.
    if not os.path.isabs(a.outdir):
        a.outdir = os.path.join(PROJECT_DIR, a.outdir)
    os.makedirs(a.outdir, exist_ok=True)

    jobs = [] if (a.extra and a.only_extra) else [(str(k), MATCHUPS[k]) for k in a.matchups]
    if a.extra:
        jobs += list(EXTRA[a.extra].items())

    rows, boards = [], []
    for mid, (b, w) in jobs:
        pairs = [(b, w, False)] + ([(w, b, True)] if a.swap else [])
        for first, second, swapped in pairs:
            for r in range(1, a.runs + 1):
                res = play(first, second, a.variant, a.mm_depth, a.ab_depth, a.time_limit,
                           verbose=a.verbose)
                res.update(matchup=mid, run=r, swapped=swapped)
                rows.append(res)
                win = {1: res["black"], 2: res["white"], 0: "draw"}[res["winner"]]
                print(f"[{mid}{'s' if swapped else ''} run {r}] B={res['black']} vs W={res['white']} "
                      f"-> winner {win} in {res['total_moves']} moves | "
                      f"nodes B/W {res['black_nodes']}/{res['white_nodes']} | "
                      f"captures B/W {res['black_captures']}/{res['white_captures']} | "
                      f"avg time/move B/W {avg(res['black_time'], res['black_moves']):.3f}/"
                      f"{avg(res['white_time'], res['white_moves']):.3f}s", flush=True)
                boards.append(f"=== {a.variant} matchup {mid}{'(swapped)' if swapped else ''} run {r}: "
                              f"Black={res['black']}  White={res['white']}  winner={win} ===\n"
                              f"{res['board']}\n")

    fields = ["variant", "matchup", "run", "swapped", "black", "white", "winner", "total_moves",
              "black_nodes", "white_nodes", "black_moves", "white_moves", "black_time", "white_time",
              "black_captures", "white_captures", "black_left", "white_left"]
    with open(os.path.join(a.outdir, "games.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(a.outdir, "boards.txt"), "w") as f:
        f.write("\n".join(boards))

    print("\n================ SUMMARY ================")
    summ = []
    keys = sorted({(r["matchup"], r["swapped"]) for r in rows}, key=lambda x: (str(x[0]), x[1]))
    for key in keys:
        g = [r for r in rows if (r["matchup"], r["swapped"]) == key]
        bw = sum(r["winner"] == 1 for r in g); ww = sum(r["winner"] == 2 for r in g)
        bm = sum(r["black_moves"] for r in g); wm = sum(r["white_moves"] for r in g)
        s = dict(variant=a.variant, matchup=key[0], swapped=key[1], games=len(g),
                 black=g[0]["black"], white=g[0]["white"],
                 black_wins=bw, white_wins=ww, draws=len(g) - bw - ww,
                 avg_total_moves=statistics.mean(r["total_moves"] for r in g),
                 black_nodes_total=statistics.mean(r["black_nodes"] for r in g),
                 white_nodes_total=statistics.mean(r["white_nodes"] for r in g),
                 black_nodes_per_move=avg(sum(r["black_nodes"] for r in g), bm),
                 white_nodes_per_move=avg(sum(r["white_nodes"] for r in g), wm),
                 black_sec_per_move=avg(sum(r["black_time"] for r in g), bm),
                 white_sec_per_move=avg(sum(r["white_time"] for r in g), wm),
                 black_captures=statistics.mean(r["black_captures"] for r in g),
                 white_captures=statistics.mean(r["white_captures"] for r in g))
        summ.append(s)
        print(f"\n[{a.variant}] Matchup {s['matchup']}{' (swapped)' if s['swapped'] else ''}: "
              f"Black {s['black']} vs White {s['white']}  ({s['games']} games)")
        print(f"  wins B/W/draw: {bw}/{ww}/{s['draws']}   avg total moves: {s['avg_total_moves']:.1f}")
        print(f"  nodes/game  B/W: {s['black_nodes_total']:.0f} / {s['white_nodes_total']:.0f}")
        print(f"  nodes/move  B/W: {s['black_nodes_per_move']:.0f} / {s['white_nodes_per_move']:.0f}")
        print(f"  sec/move    B/W: {s['black_sec_per_move']:.3f} / {s['white_sec_per_move']:.3f}")
        print(f"  captures    B/W: {s['black_captures']:.1f} / {s['white_captures']:.1f}")
    with open(os.path.join(a.outdir, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0])); wr.writeheader(); wr.writerows(summ)
    print(f"\nWrote {a.outdir}/games.csv, summary.csv, boards.txt")


if __name__ == "__main__":
    main()
