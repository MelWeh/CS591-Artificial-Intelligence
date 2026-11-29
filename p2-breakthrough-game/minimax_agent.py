from model import *


class MinimaxAgent:
    """Plain depth-limited minimax (no pruning). `type` is kept for old callers and ignored:
    the board size is read from the matrix. workers_to_win = 1 (original) or 3."""

    def __init__(self, boardmatrix, turn, depth, function, type=0, workers_to_win=1):
        self.boardmatrix = boardmatrix
        self.turn = turn
        self.maxdepth = depth
        self.function = function
        self.workers_to_win = workers_to_win
        self.nodes = 0
        self.piece_num = 0

    def max_value(self, state, depth):
        if depth == self.maxdepth or state.isgoalstate() != 0:
            return state.utility(self.turn)
        actions = state.available_actions()
        if not actions:
            return state.utility(self.turn)
        v = MINNUM
        for action in actions:
            v = max(v, self.min_value(state.transfer(action), depth + 1))
            self.nodes += 1
        return v

    def min_value(self, state, depth):
        if depth == self.maxdepth or state.isgoalstate() != 0:
            return state.utility(self.turn)
        actions = state.available_actions()
        if not actions:
            return state.utility(self.turn)
        v = MAXNUM
        for action in actions:
            v = min(v, self.max_value(state.transfer(action), depth + 1))
            self.nodes += 1
        return v

    def minimax_decision(self, verbose=False):
        initialstate = make_state(self.boardmatrix, self.turn, self.function, self.workers_to_win)
        final_action = None
        v = MINNUM
        for action in initialstate.available_actions():
            self.nodes += 1
            new_state = initialstate.transfer(action)
            if new_state.isgoalstate():
                final_action = action
                break
            minresult = self.min_value(new_state, 1)
            if final_action is None or minresult > v:
                final_action = action
                v = minresult
        final_state = initialstate.transfer(final_action)
        self.piece_num = final_state.white_num if self.turn == 1 else final_state.black_num
        if verbose:
            print(final_action.getString())
        return final_state, self.nodes, self.piece_num
