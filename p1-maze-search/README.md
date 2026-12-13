# CS 591 Project 1 — Maze Search

Breadth-first search (BFS) and A* search that guide a Pacman-style agent through mazes.

- **Part 1 (single goal):** find the shortest path from the start to the one dot in the maze.
- **Part 2 (multiple goals):** find the shortest path that eats every dot.

**Team:** Melissa W. · Hasibur R.

## Requirements

Python 3.10 or newer. The code uses only the standard library, so there is nothing to install and no virtual environment is needed.

## Files

| File | Contents |
| --- | --- |
| `maze.py` | Loads a maze from a `.lay` file, defines the Part 1 and Part 2 search problems, and draws a path onto the maze. Also precomputes real walking distances between cells for the Part 2 heuristic. |
| `bfs.py` | Breadth-first search, used for both parts. |
| `astar.py` | A* search and its three heuristics. |
| `run.py` | Runs every algorithm on every maze, prints the results, and saves each solved maze to `results/`. |
| `mazes/` | The maze layouts provided with the assignment (`.lay` files). |
| `results/` | Created by `run.py`: one text file per maze and algorithm, showing the path. |

## How to run

In a PowerShell terminal (VS Code: **Terminal → New Terminal**), from the `p1-maze-search` folder:

```powershell
python run.py
```

To run it from the repo root instead:

```powershell
python p1-maze-search\run.py
```

Both commands work, because the script finds `mazes/` and `results/` relative to its own location.

For each maze and algorithm, the script prints:

- the maze with the path drawn on it (`.` marks every square the agent visits)
- **path cost:** the number of steps in the solution
- **nodes expanded:** how many states the search took off the frontier
- **max depth:** the deepest state reached
- **max fringe:** the largest number of states waiting on the frontier at once

The same maze drawing is saved as `results/<maze>_<algorithm>.txt`, for example `results/bigMaze_Astar_manhattan.txt`.

## Mazes

| Part | Mazes |
| --- | --- |
| 1 (single goal) | `smallMaze`, `mediumMaze`, `bigMaze`, `openMaze` |
| 2 (multiple goals) | `tinySearch`, `smallSearch`, `trickySearch` |

In the `.lay` files, `%` is a wall, `P` is the start and `.` is a dot.

## How the search problems are set up

- **Part 1:** a state is just the agent's position, `(row, col)`. The goal is the square with the single dot.
- **Part 2:** a state is the agent's position plus the set of dots not yet eaten, `((row, col), frozenset of dots)`. Moving onto a dot removes it from the set, and the goal is reached when the set is empty. This makes the state space far larger, so Part 2 searches stop after 2,000,000 expansions (`LIMIT` in `run.py`).

Every move (up, down, left or right) costs 1.

## Algorithms

**BFS** expands states in order of distance from the start, so the first time it reaches the goal, the path is the shortest. It remembers every state it has seen and never adds the same state twice.

**A\*** always expands the state with the lowest f = g + h, where g is the steps taken so far and h is the heuristic's estimate of the steps left. When two states tie on f, it expands the one with the larger g, the one closer to the goal. Once a state has been expanded it is not expanded again.

## Heuristics

All three heuristics never overestimate the remaining cost (they are admissible), so A* still finds a shortest path.

| Heuristic | Part | Estimate of the steps left |
| --- | --- | --- |
| `manhattan` | 1 | Manhattan distance from the agent to the goal, ignoring walls. |
| `farthest_manhattan` | 2 | Manhattan distance to the farthest dot still left. The agent must reach that dot eventually, so it is a lower bound. |
| `farthest_maze` | 2 | The real walking distance, around walls, to the farthest dot still left. It is always at least as large as `farthest_manhattan` while still being a lower bound, so A* expands fewer states. Distances are computed once with BFS from every dot, in `maze.py`. |

## References

- S. Russell and P. Norvig, _Artificial Intelligence: A Modern Approach_, 4th ed., Chapter 3 (uninformed and informed search).
- Maze layouts: the `.lay` files provided with the assignment, in the Pacman layout format.
