import pygame
# from pygame.locals import *
import sys, os, math

# folder holding this file: images and logs are found/saved here wherever the game is started from
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
from minimax_agent import *
from model import *
from alpha_beta_agent import *
import time, csv, datetime

class BreakthroughGame:
    def __init__(self):
        pygame.init()
        self.width, self.height = 700, 560
        self.sizeofcell = int(560/8)
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.screen.fill([255, 255, 255])
        # chessboard and workers
        self.board = 0
        self.blackchess = 0
        self.whitechess = 0
        self.outline = 0
        self.reset = 0
        self.winner = 0
        self.computer = None

        # status 0: origin;  1: ready to move; 2: end
        # turn 1: black 2: white
        self.status = 0
        self.turn = 1
        # Variable for moving
        self.ori_x = 0
        self.ori_y = 0
        self.new_x = 0
        self.new_y = 0

        # matrix for position of chess, 0 - empty, 1 - black, 2 - white
        self.boardmatrix = [[1, 1, 1, 1, 1, 1, 1, 1],
                            [1, 1, 1, 1, 1, 1, 1, 1],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [2, 2, 2, 2, 2, 2, 2, 2],
                            [2, 2, 2, 2, 2, 2, 2, 2]]

        self.total_nodes_1 = 0
        self.total_nodes_2 = 0
        self.total_time_1 = 0
        self.total_time_2 = 0
        self.total_step_1 = 0
        self.total_step_2 = 0
        self.eat_piece = 0
        # Caption
        pygame.display.set_caption("Breakthrough!")
        self.font = pygame.font.SysFont(None, 56)
        self.small_font = pygame.font.SysFont(None, 21)
        self.tiny_font = pygame.font.SysFont(None, 17)
        # ---- human vs AI settings (keyboard, see handle_key) ----
        self.ai_enabled = False   # [A] the AI plays one side after each human move
        self.ai_side = 2          # [S] 2 = AI is White (human is Black and moves first), 1 = AI is Black
        self.search_type = 2      # [M] 1 = minimax, 2 = alpha-beta
        self.ai_depth = 4         # [+]/[-] search depth
        self.ai_eval = 3          # [1]-[4] Offensive 1, Defensive 1, Offensive 2, Defensive 2
        self.move_count = 0
        self.logged = False
        self.ai_nodes = 0
        self.ai_time = 0.0
        self.ai_moves = 0

        # initialize pygame clock
        self.clock = pygame.time.Clock()
        self.initgraphics()

    def run(self):
        self.clock.tick(60)

        # clear the screen
        self.screen.fill([255, 255, 255])


        if self.status == 5:
            # Black
            if self.turn == 1:
                start = time.process_time()
                self.ai_move(self.search_type, self.ai_eval)
                self.total_time_1 += (time.process_time() - start)
                self.total_step_1 += 1
                print('total_step_1 = ', self.total_step_1,
                      'total_nodes_1 = ', self.total_nodes_1,
                      'node_per_move_1 = ', self.total_nodes_1 / self.total_step_1,
                      'time_per_move_1 = ', self.total_time_1 / self.total_step_1,
                      'have_eaten = ', self.eat_piece)
            elif self.turn == 2:
                start = time.process_time()
                self.ai_move(self.search_type, self.ai_eval)
                self.total_time_2 += (time.process_time() - start)
                self.total_step_2 += 1
                print('total_step_2 = ', self.total_step_2,
                      'total_nodes_2 = ', self.total_nodes_2,
                      'node_per_move_2 = ', self.total_nodes_2 / self.total_step_2,
                      'time_per_move_2 = ', self.total_time_2 / self.total_step_2,
                      'have_eaten: ', self.eat_piece)
        # human vs AI: the AI answers as soon as it is its turn
        elif self.ai_enabled and self.status != 3 and self.turn == self.ai_side:
            self.ai_move(self.search_type, self.ai_eval)

        # Events accepting
        for event in pygame.event.get():
            # Quit if close the windows
            if event.type == pygame.QUIT:
                exit()
            elif event.type == pygame.KEYDOWN:
                self.handle_key(event.key)
            # reset button pressed
            elif event.type == pygame.MOUSEBUTTONDOWN and self.isreset(event.pos):
                self.boardmatrix = [[1, 1, 1, 1, 1, 1, 1, 1],
                            [1, 1, 1, 1, 1, 1, 1, 1],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0],
                            [2, 2, 2, 2, 2, 2, 2, 2],
                            [2, 2, 2, 2, 2, 2, 2, 2]]
                self.turn = 1
                self.status = 0
                self.reset_game_stats()
            # computer button pressed
            elif event.type == pygame.MOUSEBUTTONDOWN and self.iscomputer(event.pos):
                self.ai_move(self.search_type, self.ai_eval)

            elif event.type == pygame.MOUSEBUTTONDOWN and self.isauto(event.pos):
                self.status = 5

            # ====================================================================================
            # select chess
            elif event.type == pygame.MOUSEBUTTONDOWN and self.status == 0:
                x, y = event.pos
                coor_y = math.floor(x / self.sizeofcell)
                coor_x = math.floor(y / self.sizeofcell)
                if self.boardmatrix[coor_x][coor_y] == self.turn:
                    self.status = 1
                    self.ori_y = math.floor(x / self.sizeofcell)
                    self.ori_x = math.floor(y / self.sizeofcell)
            # check whether the selected chess can move, otherwise select other chess
            elif event.type == pygame.MOUSEBUTTONDOWN and self.status == 1:
                x, y = event.pos
                self.new_y = math.floor(x / self.sizeofcell)
                self.new_x = math.floor(y / self.sizeofcell)
                if self.isabletomove():
                    self.movechess()
                    if self.isgoalstate():
                        self.status = 3
                elif self.boardmatrix[self.new_x][self.new_y] == self.boardmatrix[self.ori_x][self.ori_y]:
                    self.ori_x = self.new_x
                    self.ori_y = self.new_y
                    # display the board and chess
        if self.status == 3 and not self.logged:
            self.log_game()
        self.display()
        # update the screen
        pygame.display.flip()

    # load the graphics and rescale them
    def initgraphics(self):
        self.board = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'chessboard.jpg'))
        self.board = pygame.transform.scale(self.board, (560, 560))
        self.blackchess = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'blackchess.png'))
        self.blackchess = pygame.transform.scale(self.blackchess, (self.sizeofcell- 20, self.sizeofcell - 20))
        self.whitechess = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'whitechess.png'))
        self.whitechess = pygame.transform.scale(self.whitechess, (self.sizeofcell - 20, self.sizeofcell - 20))
        self.outline = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'square-outline.png'))
        self.outline = pygame.transform.scale(self.outline, (self.sizeofcell, self.sizeofcell))
        self.reset = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'reset.jpg'))
        self.reset = pygame.transform.scale(self.reset, (80, 80))
        self.winner = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'winner.png'))
        self.winner = pygame.transform.scale(self.winner, (250, 250))
        self.computer = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'computer.png'))
        self.computer = pygame.transform.scale(self.computer, (80, 80))
        self.auto = pygame.image.load_extended(os.path.join(PROJECT_DIR, 'src', 'auto.png'))
        self.auto = pygame.transform.scale(self.auto, (80, 80))

    # display the graphics in the window
    def display(self):
        self.screen.blit(self.board, (0, 0))
        self.screen.blit(self.reset, (590, 50))
        self.screen.blit(self.computer, (590, 200))
        self.screen.blit(self.auto, (590, 340))
        self.draw_panel()
        for i in range(8):
            for j in range(8):
                if self.boardmatrix[i][j] == 1:
                    self.screen.blit(self.blackchess, (self.sizeofcell * j + 10, self.sizeofcell * i + 10))
                elif self.boardmatrix[i][j] == 2:
                    self.screen.blit(self.whitechess, (self.sizeofcell * j + 10, self.sizeofcell * i + 10))
        if self.status == 1:
            # only downward is acceptable
            if self.boardmatrix[self.ori_x][self.ori_y] == 1:
                x1 = self.ori_x + 1
                y1 = self.ori_y - 1
                x2 = self.ori_x + 1
                y2 = self.ori_y + 1
                x3 = self.ori_x + 1
                y3 = self.ori_y
                # left down
                if y1 >= 0 and self.boardmatrix[x1][y1] != 1:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y1, self.sizeofcell * x1))
                # right down
                if y2 <= 7 and self.boardmatrix[x2][y2] != 1:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y2, self.sizeofcell * x2))
                # down
                if x3 <= 7 and self.boardmatrix[x3][y3] == 0:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y3, self.sizeofcell * x3))

            if self.boardmatrix[self.ori_x][self.ori_y] == 2:
                x1 = self.ori_x - 1
                y1 = self.ori_y - 1
                x2 = self.ori_x - 1
                y2 = self.ori_y + 1
                x3 = self.ori_x - 1
                y3 = self.ori_y
                # left up
                if y1 >= 0 and self.boardmatrix[x1][y1] != 2:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y1, self.sizeofcell * x1))
                # right up
                if y2 <= 7 and self.boardmatrix[x2][y2] != 2:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y2, self.sizeofcell * x2))
                # up
                if x3 >= 0 and self.boardmatrix[x3][y3] == 0:
                    self.screen.blit(self.outline,
                                     (self.sizeofcell * y3, self.sizeofcell * x3))
        if self.status == 3:
            # keep the trophy picture and add who won underneath it
            self.screen.blit(self.winner, (100, 100))
            winner = self.get_winner()
            text = (winner + " wins!") if winner else "Game over"
            fg = (255, 255, 255) if winner == "Black" else (0, 0, 0)
            bg = (30, 30, 30) if winner == "Black" else (240, 240, 240)
            label = self.font.render(text, True, fg)
            box = label.get_rect(center=(225, 385)).inflate(40, 20)
            pygame.draw.rect(self.screen, bg, box, border_radius=10)
            pygame.draw.rect(self.screen, (200, 160, 60), box, 3, border_radius=10)
            self.screen.blit(label, label.get_rect(center=box.center))

    def get_winner(self):
        """Return "Black", "White" or None, read directly from the board."""
        if 2 in self.boardmatrix[0] or not any(1 in row for row in self.boardmatrix):
            return "White"
        if 1 in self.boardmatrix[7] or not any(2 in row for row in self.boardmatrix):
            return "Black"
        return None

    def movechess(self):
        self.move_count += 1
        self.boardmatrix[self.new_x][self.new_y] = self.boardmatrix[self.ori_x][self.ori_y]
        self.boardmatrix[self.ori_x][self.ori_y] = 0
        if self.turn == 1:
            self.turn = 2
        elif self.turn == 2:
            self.turn = 1
        self.status = 0

    def isreset(self, pos):
        x, y = pos
        if 670 >= x >= 590 and 50 <= y <= 130:
            return True
        return False

    def iscomputer(self, pos):
        x, y = pos
        if 590 <= x <= 670 and 200 <= y <= 280:
            return True
        return False

    def isauto(self, pos):
        x, y = pos
        if 590 <= x <= 670 and 340 <= y <= 420:
            return True
        return False

    def isabletomove(self):
        if (self.boardmatrix[self.ori_x][self.ori_y] == 1
            and self.boardmatrix[self.new_x][self.new_y] != 1
            and self.new_x - self.ori_x == 1
            and self.ori_y - 1 <= self.new_y <= self.ori_y + 1
            and not (self.ori_y == self.new_y and self.boardmatrix[self.new_x][self.new_y] == 2)) \
            or (self.boardmatrix[self.ori_x][self.ori_y] == 2
                and self.boardmatrix[self.new_x][self.new_y] != 2
                and self.ori_x - self.new_x == 1
                and self.ori_y - 1 <= self.new_y <= self.ori_y + 1
                and not (self.ori_y == self.new_y and self.boardmatrix[self.new_x][self.new_y] == 1)):
            return 1
        return 0

    EVAL_NAMES = {1: "Offensive 1", 2: "Defensive 1", 3: "Offensive 2", 4: "Defensive 2"}

    def ai_move(self, searchtype, evaluation):
        """One AI move for the side to move, using the selected search / evaluation / depth."""
        start = time.perf_counter()
        if searchtype == 1:
            nodes = self.ai_move_minimax(evaluation)
        else:
            nodes = self.ai_move_alphabeta(evaluation)
        self.ai_time += time.perf_counter() - start
        self.ai_nodes += nodes
        self.ai_moves += 1
        return nodes

    def _apply_ai_result(self, board, nodes, piece):
        self.boardmatrix = board.getMatrix()
        if self.turn == 1:
            self.total_nodes_1 += nodes
            self.turn = 2
        elif self.turn == 2:
            self.total_nodes_2 += nodes
            self.turn = 1
        self.move_count += 1
        self.eat_piece = 16 - piece
        if self.isgoalstate():
            self.status = 3

    def ai_move_minimax(self, function_type):
        depth = min(self.ai_depth, 4)          # plain minimax is too slow beyond depth 4
        board, nodes, piece = MinimaxAgent(self.boardmatrix, self.turn, depth, function_type).minimax_decision()
        self._apply_ai_result(board, nodes, piece)
        return nodes

    def ai_move_alphabeta(self, function_type):
        board, nodes, piece = AlphaBetaAgent(self.boardmatrix, self.turn, self.ai_depth, function_type).alpha_beta_decision()
        self._apply_ai_result(board, nodes, piece)
        return nodes

    # ---------------- human vs AI: settings, panel, logging ----------------
    def settings_locked(self):
        """Settings can only change before the first move of a game (or after it ended)."""
        return self.move_count > 0 and self.status != 3

    def handle_key(self, key):
        if self.settings_locked():
            return
        if key == pygame.K_a:
            self.ai_enabled = not self.ai_enabled
        elif key == pygame.K_s:
            self.ai_side = 3 - self.ai_side
        elif key == pygame.K_m:
            self.search_type = 3 - self.search_type
        elif key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.ai_depth = min(7, self.ai_depth + 1)
        elif key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.ai_depth = max(1, self.ai_depth - 1)
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.ai_eval = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3, pygame.K_4: 4}[key]
        if self.search_type == 1:
            self.ai_depth = min(self.ai_depth, 4)

    def reset_game_stats(self):
        self.move_count = 0
        self.logged = False
        self.ai_nodes = 0
        self.ai_time = 0.0
        self.ai_moves = 0
        self.total_nodes_1 = self.total_nodes_2 = 0
        self.eat_piece = 0

    def draw_panel(self):
        def put(text, y, font, color=(0, 0, 0)):
            self.screen.blit(font.render(text, True, color), (566, y))
        if self.status != 3:
            put("Turn: " + ("Black" if self.turn == 1 else "White"), 14, self.small_font)
        search = ("Minimax d=%d" % min(self.ai_depth, 4)) if self.search_type == 1 else ("Alpha-beta d=%d" % self.ai_depth)
        put("AI: " + ("ON" if self.ai_enabled else "OFF"), 432, self.small_font,
            (0, 130, 0) if self.ai_enabled else (160, 0, 0))
        put("AI is " + ("White" if self.ai_side == 2 else "Black"), 451, self.small_font)
        put(search, 470, self.small_font)
        put(self.EVAL_NAMES[self.ai_eval], 489, self.small_font)
        if self.settings_locked():
            put("Reset to change", 512, self.tiny_font, (120, 120, 120))
        else:
            put("A:AI S:side M:search", 512, self.tiny_font, (120, 120, 120))
            put("1-4:eval  +/-:depth", 528, self.tiny_font, (120, 120, 120))

    def log_game(self):
        """Append one line per finished human-vs-AI game to human_vs_ai_log.csv (for the report)."""
        self.logged = True
        if not self.ai_enabled:
            return
        winner = self.get_winner()
        human_side = "Black" if self.ai_side == 2 else "White"
        row = [datetime.datetime.now().isoformat(timespec="seconds"), human_side,
               "minimax" if self.search_type == 1 else "alpha-beta",
               min(self.ai_depth, 4) if self.search_type == 1 else self.ai_depth,
               self.EVAL_NAMES[self.ai_eval], winner,
               "human wins" if winner == human_side else "AI wins",
               self.move_count,
               round(self.ai_nodes / self.ai_moves) if self.ai_moves else 0,
               round(self.ai_time / self.ai_moves, 3) if self.ai_moves else 0]
        path = os.path.join(PROJECT_DIR, "human_vs_ai_log.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "human_plays", "ai_search", "ai_depth", "ai_eval", "winner",
                            "result", "total_moves", "ai_nodes_per_move", "ai_sec_per_move"])
            w.writerow(row)

    def isgoalstate(self, base=0):
        if base == 0:
            return self.get_winner() is not None
        else:
            count = 0
            for i in self.boardmatrix[0]:
                if i == 2:
                    count += 1
            if count == 3:
                return True
            count = 0
            for i in self.boardmatrix[7]:
                if i == 1:
                    count += 1
            if count == 3:
                return True
            count1 = 0
            count2 = 0
            for line in self.boardmatrix:
                for i in line:
                    if i == 1:
                        count1 += 1
                    elif i == 2:
                        count2 += 1
            if count1 <= 2 or count2 <= 2:
                return True
        return False

def main():
    game = BreakthroughGame()
    while 1:
        game.run()


if __name__ == '__main__':
    main()
