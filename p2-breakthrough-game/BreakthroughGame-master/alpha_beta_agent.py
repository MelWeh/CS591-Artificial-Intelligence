import time
from model import *


class AlphaBetaAgent:
    """Alpha-beta search with cheap move ordering (win > capture > advancement).
    The board size is read from the matrix; workers_to_win = 1 (original) or 3."""

    def __init__(self, boardmatrix, turn, depth, function, type=0, workers_to_win=1):
        self.boardmatrix = boardmatrix
        self.turn = turn            # the player this agent plays (1 = black, 2 = white)
        self.maxdepth = depth
        self.function = function
        self.workers_to_win = workers_to_win
        self.nodes = 0
        self.piece_num = 0

    # ---------- move ordering ----------
    def orderaction(self, action, state):
        """Higher score = search earlier. Scored from the mover's point of view, so BOTH max and
        min nodes sort descending (best move for whoever is moving first). No transfer() needed."""
        new_pos = single_move(action.coordinate, action.direction, action.turn)
        if action.turn == 1:
            enemy, last_row, advance = state.white_positions, state.height - 1, new_pos[0]
        else:
            enemy, last_row, advance = state.black_positions, 0, state.height - 1 - new_pos[0]
        score = advance * 100
        if new_pos[0] == last_row:
            # reaching the base wins outright when k == 1; with k == 3 it is only strong progress
            score += 100000 if state.workers_to_win == 1 else 3000
        if new_pos in enemy:
            score += 5000            # capture
        return score

    def ordered_actions(self, state):
        return sorted(state.available_actions(),
                      key=lambda a: self.orderaction(a, state), reverse=True)

    # ---------- search ----------
    def max_value(self, state, alpha, beta, depth):
        if depth == self.maxdepth or state.isgoalstate() != 0:
            return state.utility(self.turn)
        actions = self.ordered_actions(state)
        if not actions:
            return state.utility(self.turn)
        v = MINNUM
        for action in actions:
            self.nodes += 1
            v = max(v, self.min_value(state.transfer(action), alpha, beta, depth + 1))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    def min_value(self, state, alpha, beta, depth):
        if depth == self.maxdepth or state.isgoalstate() != 0:
            return state.utility(self.turn)
        actions = self.ordered_actions(state)
        if not actions:
            return state.utility(self.turn)
        v = MAXNUM
        for action in actions:
            self.nodes += 1
            v = min(v, self.max_value(state.transfer(action), alpha, beta, depth + 1))
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    def alpha_beta_decision(self, verbose=False):
        initialstate = make_state(self.boardmatrix, self.turn, self.function, self.workers_to_win)
        final_action = None
        v = MINNUM
        for action in self.ordered_actions(initialstate):
            self.nodes += 1
            new_state = initialstate.transfer(action)
            if new_state.isgoalstate():          # take an immediate win
                final_action = action
                break
            # alpha = v: later root moves are pruned against the best move found so far
            minresult = self.min_value(new_state, v, MAXNUM, 1)
            if final_action is None or minresult > v:
                final_action = action
                v = minresult
        final_state = initialstate.transfer(final_action)
        self.piece_num = final_state.white_num if self.turn == 1 else final_state.black_num
        if verbose:
            print(v, final_action.getString())
        return final_state, self.nodes, self.piece_num


class SearchTimeout(Exception):
    pass


class AlphaBetaIDAgent(AlphaBetaAgent):
    """ADVANCED TECHNIQUES: alpha-beta + iterative deepening + transposition table.

    * Iterative deepening: search depth 1, 2, ... max_depth. Each finished iteration gives the
      next one a better root move order, and the best move of the last COMPLETED iteration is
      always available, so a time limit can stop the search at any moment (anytime behaviour).
    * Transposition table: positions reached by different move orders are searched once.
      Key = (black squares, white squares, side to move). Each entry stores the remaining depth,
      the value, whether it is exact / a lower bound / an upper bound, and the best move,
      which is tried first the next time the position is seen (hash-move ordering).
    The table is cleared for every decision (leaf values contain random tie-break noise and are
    always seen from the perspective of the player to move at the root).
    """
    EXACT, LOWER, UPPER = 0, 1, 2

    def __init__(self, boardmatrix, turn, depth, function, type=0, workers_to_win=1,
                 time_limit=None, use_tt=True):
        super().__init__(boardmatrix, turn, depth, function, type, workers_to_win)
        self.time_limit = time_limit      # seconds per move (None = always finish max depth)
        self.use_tt = use_tt
        self.tt = {}
        self.tt_hits = 0
        self.depth_reached = 0
        self._deadline = None

    @staticmethod
    def _mkey(action):
        return (action.coordinate, action.direction)

    def _order(self, state, tt_move):
        actions = self.ordered_actions(state)
        if tt_move is not None:
            for i, a in enumerate(actions):
                if self._mkey(a) == tt_move:
                    actions.insert(0, actions.pop(i))
                    break
        return actions

    def _tick(self):
        if self._deadline is not None and (self.nodes & 255) == 0 \
                and time.perf_counter() > self._deadline:
            raise SearchTimeout()

    def _search(self, state, alpha, beta, depth, limit, maximizing):
        if depth == limit or state.isgoalstate() != 0:
            return state.utility(self.turn)
        remaining = limit - depth
        alpha_orig = alpha
        key, tt_move = None, None
        if self.use_tt:
            key = (frozenset(state.black_positions), frozenset(state.white_positions), state.turn)
            entry = self.tt.get(key)
            if entry is not None:
                e_rem, e_val, e_flag, e_move = entry
                tt_move = e_move
                if e_rem >= remaining:
                    if e_flag == self.EXACT:
                        self.tt_hits += 1
                        return e_val
                    if e_flag == self.LOWER:
                        alpha = max(alpha, e_val)
                    else:
                        beta = min(beta, e_val)
                    if alpha >= beta:
                        self.tt_hits += 1
                        return e_val
        actions = self._order(state, tt_move)
        if not actions:
            return state.utility(self.turn)
        best_move = None
        if maximizing:
            v = MINNUM
            for action in actions:
                self.nodes += 1
                self._tick()
                child = self._search(state.transfer(action), alpha, beta, depth + 1, limit, False)
                if child > v:
                    v, best_move = child, self._mkey(action)
                if v >= beta:
                    break
                alpha = max(alpha, v)
        else:
            v = MAXNUM
            for action in actions:
                self.nodes += 1
                self._tick()
                child = self._search(state.transfer(action), alpha, beta, depth + 1, limit, True)
                if child < v:
                    v, best_move = child, self._mkey(action)
                if v <= alpha:
                    break
                beta = min(beta, v)
        if self.use_tt:
            flag = self.UPPER if v <= alpha_orig else (self.LOWER if v >= beta else self.EXACT)
            old = self.tt.get(key)
            if old is None or old[0] <= remaining:
                self.tt[key] = (remaining, v, flag, best_move)
        return v

    def alpha_beta_decision(self, verbose=False):
        start = time.perf_counter()
        self._deadline = start + self.time_limit if self.time_limit else None
        initialstate = make_state(self.boardmatrix, self.turn, self.function, self.workers_to_win)
        root = self.ordered_actions(initialstate)
        # an immediate win needs no search
        for action in root:
            if initialstate.transfer(action).isgoalstate() == self.turn:
                self.nodes += 1
                final = initialstate.transfer(action)
                self.piece_num = final.white_num if self.turn == 1 else final.black_num
                self.depth_reached = 1
                return final, self.nodes, self.piece_num
        best_action = root[0]
        prev_scores = {}
        for limit in range(1, self.maxdepth + 1):
            try:
                order = sorted(root, key=lambda a: prev_scores.get(self._mkey(a), MINNUM), reverse=True) \
                    if prev_scores else root
                scores, v, best = {}, MINNUM, None
                for action in order:
                    self.nodes += 1
                    child = initialstate.transfer(action)
                    val = self._search(child, v, MAXNUM, 1, limit, False)
                    scores[self._mkey(action)] = val
                    if best is None or val > v:
                        v, best = val, action
                best_action, prev_scores = best, scores
                self.depth_reached = limit
            except SearchTimeout:
                break
            if self._deadline is not None and time.perf_counter() > self._deadline:
                break
        final_state = initialstate.transfer(best_action)
        self.piece_num = final_state.white_num if self.turn == 1 else final_state.black_num
        if verbose:
            print("depth", self.depth_reached, best_action.getString())
        return final_state, self.nodes, self.piece_num
