"""
Benchmark for the ADVANCED-TECHNIQUES bonus: plain alpha-beta vs iterative deepening (ID) vs ID + transposition table (TT).

  python bench_engines.py            # prints three tables used in the report
                                     # and saves them to results/bench.txt in this project folder

Uses the deterministic Offensive 2 evaluation so that repeated runs give identical numbers.
Positions = 12 midgame positions reached by random play from the start position.
"""
import copy, os, random, statistics, sys, time
from model import initial_boardmatrix, make_state, MINNUM, MAXNUM
from alpha_beta_agent import AlphaBetaAgent, AlphaBetaIDAgent

F = 3   # Offensive 2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))   # folder holding this file
OUT_FILE = os.path.join(PROJECT_DIR, "results", "bench.txt")


class Tee:
    """Write everything printed to both the terminal and a file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def positions(n=12):
    out = []
    seed = 100
    while len(out) < n:
        rnd = random.Random(seed); seed += 1
        s = make_state(copy.deepcopy(initial_boardmatrix), 1, F)
        for _ in range(rnd.randint(8, 22)):
            if s.isgoalstate():
                break
            s = s.transfer(rnd.choice(s.available_actions()))
        if not s.isgoalstate():
            out.append(s)
    return out


def timed(make, state):
    ag = make(state.getMatrix(), state.turn)
    t = time.perf_counter(); ag.alpha_beta_decision()
    return ag, time.perf_counter() - t


def main():
    P = positions()
    m = statistics.mean

    print("TABLE 1 - same depth: nodes expanded and seconds per decision (mean of 12 positions)")
    print("depth | plain alpha-beta     | iterative deepening  | ID + transposition table")
    for d in (4, 5, 6):
        cells = []
        for make in (lambda b, t: AlphaBetaAgent(b, t, d, F),
                     lambda b, t: AlphaBetaIDAgent(b, t, d, F, use_tt=False),
                     lambda b, t: AlphaBetaIDAgent(b, t, d, F, use_tt=True)):
            r = [timed(make, s) for s in P]
            cells.append((m(a.nodes for a, _ in r), m(t for _, t in r)))
        print(f"  {d}   | " + " | ".join(f"{n:9.0f} nodes {t:5.2f}s" for n, t in cells))

    print("\nTABLE 2 - same time budget (0.5 s/move, max depth 12): depth completed")
    for name, tt in (("iterative deepening only", False), ("ID + transposition table", True)):
        r = []
        for s in P:
            ag = AlphaBetaIDAgent(s.getMatrix(), s.turn, 12, F, time_limit=0.5, use_tt=tt)
            ag.alpha_beta_decision(); r.append(ag.depth_reached)
        print(f"  {name:26s} mean depth {m(r):.1f}  (min {min(r)}, max {max(r)})")
    r = [timed(lambda b, t: AlphaBetaAgent(b, t, 5, F), s)[1] for s in P]
    print(f"  plain alpha-beta, fixed depth 5 takes {m(r):.2f} s/move on average")

    print("\nTABLE 3 - quality check: chosen move has the same minimax value as plain alpha-beta")
    ok = tot = 0
    for s0 in P:
        ms = s0.getMatrix()
        for d in (3, 4):
            sa = AlphaBetaAgent(ms, s0.turn, d, F).alpha_beta_decision()[0]
            sb = AlphaBetaIDAgent(ms, s0.turn, d, F).alpha_beta_decision()[0]
            # exact (full-window) minimax value of the position after each chosen move
            ev = lambda st: AlphaBetaAgent(ms, s0.turn, d, F).min_value(st, MINNUM, MAXNUM, 1)
            tot += 1
            ok += (ev(sa) == ev(sb))
    print(f"  equal value in {ok}/{tot} comparisons")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w") as f:
        terminal = sys.stdout
        sys.stdout = Tee(terminal, f)
        try:
            main()
        finally:
            sys.stdout = terminal
    print(f"Wrote {OUT_FILE}")
