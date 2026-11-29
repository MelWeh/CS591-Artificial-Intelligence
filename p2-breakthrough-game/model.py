import random

initial_boardmatrix = [[1, 1, 1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1, 1, 1],
               [0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0],
               [2, 2, 2, 2, 2, 2, 2, 2],
               [2, 2, 2, 2, 2, 2, 2, 2]]


MAXNUM = float("inf")
MINNUM = -float("inf")
MAXTUPLE = (MAXNUM, MAXNUM)
MINTUPLE = (MINNUM, MINNUM)

# direction: 1 -> left, 2 -> middle, 3 -> right
def single_move(initial_pos, direction, turn):
    if turn == 1:
        if direction == 1:
            return initial_pos[0] + 1, initial_pos[1] - 1
        elif direction == 2:
            return initial_pos[0] + 1, initial_pos[1]
        elif direction == 3:
            return initial_pos[0] + 1, initial_pos[1] + 1
    elif turn == 2:
        if direction == 1:
            return initial_pos[0] - 1, initial_pos[1] - 1
        elif direction == 2:
            return initial_pos[0] - 1, initial_pos[1]
        elif direction == 3:
            return initial_pos[0] - 1, initial_pos[1] + 1

def alterturn(turn):
    if turn == 1:
        return 2
    if turn == 2:
        return 1

class Action:
    def __init__(self, coordinate, direction, turn):
        self.coordinate = coordinate
        self.direction = direction
        self.turn = turn
    def getString(self):
        return self.coordinate, self.direction, self.turn
    def getCoordinate_x(self):
        return self.coordinate[0]

class State:
    def __init__(self,
                 boardmatrix=None,
                 black_position=None,
                 white_position=None,
                 black_num=0,
                 white_num=0,
                 turn=1,
                 function=0,
                 width=8,
                 height=8,
                 workers_to_win=1,
                 start_pieces=None):
        self.width = width
        self.height = height
        # rule variant: how many workers must reach the enemy base to win
        # (1 = original game; 3 = "3 workers to base"; the loser is also the side with < k pieces)
        self.workers_to_win = workers_to_win
        # pieces each side starts with (two full rows): 16 on 8x8, 20 on 5x10
        self.start_pieces = start_pieces if start_pieces is not None else 2 * width
        if black_position is None:
            self.black_positions = []
        else:
            self.black_positions = black_position
        if white_position is None:
            self.white_positions = []
        else:
            self.white_positions = white_position
        self.black_num = black_num
        self.white_num = white_num
        self.turn = turn
        self.function = function
        if boardmatrix is not None:
            # self.wide = len(boardmatrix[0])
            # self.height = len(boardmatrix)
            for i in range(self.height):
                for j in range(self.width):
                    if boardmatrix[i][j] == 1:
                        self.black_positions.append((i, j))
                        self.black_num += 1
                    if boardmatrix[i][j] == 2:
                        self.white_positions.append((i, j))
                        self.white_num += 1

# State.transfer(action), given an action, return a resultant state
    def transfer(self, action):
        black_pos = list(self.black_positions)
        white_pos = list(self.white_positions)

        # black move
        if action.turn == 1:
            if action.coordinate in self.black_positions:
                index = black_pos.index(action.coordinate)
                new_pos = single_move(action.coordinate, action.direction, action.turn)
                black_pos[index] = new_pos
                if new_pos in self.white_positions:
                    white_pos.remove(new_pos)
            else:
                print("Invalid action!")

        # white move
        elif action.turn == 2:
            if action.coordinate in self.white_positions:
                index = white_pos.index(action.coordinate)
                new_pos = single_move(action.coordinate, action.direction, action.turn)
                white_pos[index] = new_pos
                if new_pos in self.black_positions:
                    black_pos.remove(new_pos)
            else:
                print("Invalid action!")

        state = State(
    black_position=black_pos,
    white_position=white_pos,
    black_num=len(black_pos),
    white_num=len(white_pos),
    turn=alterturn(action.turn),
    function=self.function,
    height=self.height,
    width=self.width,
    workers_to_win=self.workers_to_win,
    start_pieces=self.start_pieces
        )
        return state
    
    def available_actions(self):
        available_actions = []
        if self.turn == 1:
            for pos in sorted(self.black_positions, key=lambda p: (p[0], -p[1]), reverse=True):
                # ======Caution!======
                if pos[0] != self.height - 1 and pos[1] != 0 and (pos[0] + 1, pos[1] - 1) not in self.black_positions:
                    available_actions.append(Action(pos, 1, 1))
                if pos[0] != self.height - 1 and (pos[0] + 1, pos[1]) not in self.black_positions and (pos[0] + 1, pos[1]) not in self.white_positions:
                    available_actions.append(Action(pos, 2, 1))
                if pos[0] != self.height - 1 and pos[1] != self.width - 1 and (pos[0] + 1, pos[1] + 1) not in self.black_positions:
                    available_actions.append(Action(pos, 3, 1))

        elif self.turn == 2:
            for pos in sorted(self.white_positions, key=lambda p: (p[0], p[1])):
                # ======Caution!======
                if pos[0] != 0 and pos[1] != 0 and (pos[0] - 1, pos[1] - 1) not in self.white_positions:
                    available_actions.append(Action(pos, 1, 2))
                if pos[0] != 0 and (pos[0] - 1, pos[1]) not in self.black_positions and (pos[0] - 1, pos[1]) not in self.white_positions:
                    available_actions.append(Action(pos, 2, 2))
                if pos[0] != 0 and pos[1] != self.width - 1 and (pos[0] - 1, pos[1] + 1) not in self.white_positions:
                    available_actions.append(Action(pos, 3, 2))

        return available_actions

    def getMatrix(self):
        matrix = [[0 for _ in range(self.width)] for _ in range(self.height)]
        for item in self.black_positions:
            matrix[item[0]][item[1]] = 1
        for item in self.white_positions:
            matrix[item[0]][item[1]] = 2
        return matrix

    # Score for a finished game. Much larger than any heuristic value, so the search
    # always prefers a win and avoids a loss whatever evaluation function is used.
    WIN_SCORE = 1000000

    def utility(self, turn):
        """Value of this position for player `turn`.

        Terminal positions (a side has won) get +/- WIN_SCORE. The evaluation
        functions below are only used for non-terminal positions, i.e. when the
        search reaches its depth limit."""
        winner = self.isgoalstate()
        if winner != 0:
            return self.WIN_SCORE if winner == turn else -self.WIN_SCORE

        if self.function == 0:
            return 0

        elif self.function == 1:
            return self.offensive_heuristic1(turn)

        elif self.function == 2:
            return self.defensive_heuristic1(turn)

        elif self.function == 3:
            return self.offensive_heuristic2(turn)

        elif self.function == 4:
            return self.defensive_heuristic2(turn)

        elif self.function == 5:
            return self.offensive_function_long(turn)

        elif self.function == 6:
            return self.defensive_function_long(turn)

        elif self.function == 7:
            return self.offensive_function_3_workers(turn)

        elif self.function == 8:
            return self.defensive_function_3_workers(turn)

        return 0






    # def myscore(self, turn):
    #     if turn == 1:
    #         return sum(pos[0] for pos in self.black_positions) \
    #                + self.winningscore(turn)
    #     elif turn == 2:
    #         return sum(self.height - 1 - pos[0] for pos in self.white_positions) \
    #                + self.winningscore(turn)
    #
    # def enemyscore(self, turn):
    #     if turn == 1:
    #         return sum(self.height - 1 - pos[0] for pos in self.white_positions) \
    #                + self.winningscore(2)
    #     elif turn == 2:
    #         return sum(pos[0] for pos in self.black_positions) \
    #                + self.winningscore(1)

    def winningscore(self, turn):
        winningvalue = 200
        g = self.isgoalstate()
        if g == 0:
            return 0
        return winningvalue if g == turn else -winningvalue

    def isgoalstate(self, type=0):
        """0 = game continues, 1 = black wins, 2 = white wins.
        Black wins when workers_to_win black workers stand on the last row, or White has
        fewer than workers_to_win pieces (k = 1 gives the original rules). `type` is
        ignored and kept only for backwards compatibility."""
        k = self.workers_to_win
        last = self.height - 1
        white_home = 0
        for p in self.white_positions:
            if p[0] == 0:
                white_home += 1
        if white_home >= k or len(self.black_positions) < k:
            return 2
        black_home = 0
        for p in self.black_positions:
            if p[0] == last:
                black_home += 1
        if black_home >= k or len(self.white_positions) < k:
            return 1
        return 0

    def get_farthest_piece(self, turn):
        if turn == 1:
            return max(pos[0] for pos in self.black_positions)
        elif turn == 2:
            return max(self.height - 1 - pos[0] for pos in self.white_positions)

# num of diagonal_pairs belongs to different color
    def get_diff_diagonal_pairs(self):
        res = 0
        for black in self.black_positions:
            if (black[0] + 1, black[1] - 1) in self.white_positions:
                res += 1
            if (black[0] + 1, black[1] + 1) in self.white_positions:
                res += 1
        return res

# num of vertical pairs for Black or White
    def get_vertical_pairs(self, turn):
        res = 0
        if turn == 1:
            for black in self.black_positions:
                if (black[0] + 1, black[1]) in self.black_positions:
                    res += 1
        elif turn == 2:
            for white in self.white_positions:
                if (white[0] + 1, white[1]) in self.white_positions:
                    res += 1
        return res


# num of pieces in baseline 1, 2, 5, 6
    def get_important_pos_baseline(self, turn):
        if turn == 1:
            return len([pos for pos in self.black_positions if pos[0] == 0 and pos[1] in [1, 2, 5, 6]])
        elif turn == 2:
            return len([pos for pos in self.white_positions if pos[0] == self.height - 1 and pos[1] in [1, 2, 5, 6]])

    def myscore(self, turn):
        if turn == 1:
            return len(self.black_positions) \
                   + sum(pos[0] for pos in self.black_positions) + self.winningscore(turn)
                   #+ max(pos[0] for pos in self.black_positions) \

        elif turn == 2:
            return len(self.white_positions) \
                   + sum(self.height - 1 - pos[0] for pos in self.white_positions) + self.winningscore(turn)
                   #+ max(self.height - 1 - pos[0] for pos in self.white_positions) \


    def enemyscore(self, turn):
        if turn == 1:
            return len(self.white_positions) \
                   + sum(self.height - 1 - pos[0] for pos in self.white_positions) + self.winningscore(2)
                   #+ max(self.height - 1 - pos[0] for pos in self.white_positions)\

        elif turn == 2:
            return len(self.black_positions) \
                   + sum(pos[0] for pos in self.black_positions) + self.winningscore(1)
                   #+ max(pos[0] for pos in self.black_positions) \

    def offensive_heuristic1(self, turn):

        if turn == 1:
            opponent = len(self.white_positions)
        else:
            opponent = len(self.black_positions)

        return 2 * (30 - opponent) + random.random()
    
    def defensive_heuristic1(self, turn):

        if turn == 1:
            mine = len(self.black_positions)
        else:
            mine = len(self.white_positions)

        return 2 * mine + random.random()
    
    def offensive_heuristic2(self, turn):
        """Offensive Heuristic 2 (designed to beat Defensive Heuristic 1).

            4 * own_progress + 10 * captured
          - 2 * enemy_progress - 5 * lost - 3 * enemy_farthest^2

        own_progress    sum of rows each of our workers has advanced
        captured        enemy workers we have taken
        enemy_progress  sum of rows each enemy worker has advanced
        lost            our workers the enemy has taken
        enemy_farthest  rows advanced by the most advanced enemy worker

        The positive terms (weights 4 and 10) make it offensive: advance and
        capture. The negative terms are smaller, but without them the search
        treats the opponent as a side that only captures, never predicts an
        enemy runner, and loses to a depth-1 greedy bot. Squaring
        enemy_farthest makes a single deep enemy runner urgent to stop."""
        last = self.height - 1
        if turn == 1:
            mine, theirs = self.black_positions, self.white_positions
            own_progress = sum(p[0] for p in mine)
            enemy_progress = sum(last - p[0] for p in theirs)
            enemy_farthest = max((last - p[0] for p in theirs), default=0)
        else:
            mine, theirs = self.white_positions, self.black_positions
            own_progress = sum(last - p[0] for p in mine)
            enemy_progress = sum(p[0] for p in theirs)
            enemy_farthest = max((p[0] for p in theirs), default=0)
        captured = self.start_pieces - len(theirs)
        lost = self.start_pieces - len(mine)

        return (4 * own_progress + 10 * captured
                - 2 * enemy_progress - 5 * lost
                - 3 * enemy_farthest * enemy_farthest)
    
    def defensive_heuristic2(self, turn):

        if turn == 1:

            remaining = len(self.black_positions)

            enemy_progress = sum(
                self.height - 1 - pos[0]
                for pos in self.white_positions
            )

            pairs = self.get_vertical_pairs(1)

        else:

            remaining = len(self.white_positions)

            enemy_progress = sum(
                pos[0]
                for pos in self.black_positions
            )

            pairs = self.get_vertical_pairs(2)

        # wins and losses are scored in utility(), so no winning term is needed here
        return (
            8 * remaining +
            15 * pairs -
            3 * enemy_progress
        )

    def offensive_function(self, turn):
        """
        2 * offensive_component + defensive_componet + tie_breaking
        """
        return 2 * self.myscore(turn) - 1 * self.enemyscore(turn)
               #+  self.get_important_pos_baseline(turn)

    def defensive_function(self, turn):
        """
        2 * defensive_component + offensive_componet + tie_breaking
        """
        return 1 * self.myscore(turn) - 2 * self.enemyscore(turn)
               #+ 2 * self.get_vertical_pairs(turn) + 4 * self.get_important_pos_baseline(turn)


    def myscore_3_workers(self, turn):
        if turn == 1:
            return len(self.black_positions) \
                   + sum(pos[0] for pos in self.black_positions) \
                   + sum(sorted([pos[0] for pos in self.black_positions], reverse=True)[0:3]) \
                   + self.winningscore(turn)
        elif turn == 2:
            return len(self.white_positions) \
                   + sum(self.height - 1 - pos[0] for pos in self.white_positions) \
                   + sum(sorted([self.height - 1 - pos[0] for pos in self.white_positions], reverse=True)[0:3]) \
                   + self.winningscore(turn)

    def enemyscore_3_workers(self, turn):
        if turn == 1:
            return len(self.white_positions) \
                   + sum(self.height - 1 - pos[0] for pos in self.white_positions) \
                   + sum(sorted([self.height - 1 - pos[0] for pos in self.white_positions], reverse=True)[0:3]) \
                   + self.winningscore(2)
        elif turn == 2:
            return len(self.black_positions) \
                   + sum(pos[0] for pos in self.black_positions) \
                   + sum(sorted([pos[0] for pos in self.black_positions], reverse=True)[0:3]) \
                   + self.winningscore(1)

    def myscore_long(self, turn):
        if turn == 1:
            return  len(self.black_positions) \
                   + 5 * sum(pos[0] for pos in self.black_positions) \
                   + self.winningscore(turn)

        elif turn == 2:
            return len(self.white_positions) \
                   + 5 *sum(self.height - 1 - pos[0] for pos in self.white_positions) \
                   + self.winningscore(turn)

    def enemyscore_long(self, turn):
        if turn == 1:
            return len(self.white_positions) \
                   + 5 * sum(self.height - 1 - pos[0] for pos in self.white_positions) \
                   + self.winningscore(2)
        elif turn == 2:
            return len(self.black_positions) \
                   + 5 * sum(pos[0] for pos in self.black_positions) \
                   + self.winningscore(1)

    def offensive_function_3_workers(self, turn):
        return 3 * self.myscore_3_workers(turn) - self.enemyscore_3_workers(turn)

    def defensive_function_3_workers(self, turn):
        return self.myscore_3_workers(turn) - 3 * self.enemyscore_3_workers(turn)

    def offensive_function_long(self, turn):
        return 4 * self.myscore_long(turn) - self.enemyscore_long(turn)

    def defensive_function_long(self, turn):
        return self.myscore_long(turn) - 4 * self.enemyscore_long(turn)

def make_state(boardmatrix, turn, function, workers_to_win=1):
    """Build a State whose board size is read from the matrix itself (8x8, 5x10, ...)."""
    return State(boardmatrix=boardmatrix, turn=turn, function=function,
                 height=len(boardmatrix), width=len(boardmatrix[0]),
                 workers_to_win=workers_to_win)
