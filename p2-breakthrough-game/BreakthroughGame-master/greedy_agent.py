from model import *


class GreedyAgent:
    """Depth-1 greedy bot: plays the move whose resulting position evaluates best.
    Returns (new_state, nodes, piece_num) like the search agents (nodes = moves examined)."""

    def __init__(self, boardmatrix, turn, function, workers_to_win=1):
        self.boardmatrix = boardmatrix
        self.turn = turn
        self.function = function
        self.workers_to_win = workers_to_win
        self.nodes = 0
        self.piece_num = 0

    def greedy_decision(self):
        state = make_state(self.boardmatrix, self.turn, self.function, self.workers_to_win)
        best_action, best_score = None, MINNUM
        for action in state.available_actions():
            self.nodes += 1
            child = state.transfer(action)
            score = MAXNUM if child.isgoalstate() else child.utility(self.turn)
            if best_action is None or score > best_score:
                best_score, best_action = score, action
        final_state = state.transfer(best_action)
        self.piece_num = final_state.white_num if self.turn == 1 else final_state.black_num
        return final_state, self.nodes, self.piece_num
