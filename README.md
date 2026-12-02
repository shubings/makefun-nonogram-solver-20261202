# makefun-nonogram-solver-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/shubings/makefun-nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/shubings/makefun-nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for make.fun's "Build the best nonogram solver, 2 December 2026" bounty (nonogram-solver-01-run-20261202), $150 in USDC. Entries close 2026-12-04 20:00 Beijing time.

## What this solver does

One program answers all ten puzzles of a set. Each puzzle is a paint-by-numbers grid (up to 70×70) whose clues come from a randomly planted grid, kept only when line solving alone cannot finish it — so the solver has to search, and any grid satisfying every clue earns the points.

The search is a CDCL solver over the cells whose theory propagator is the nonogram's own line solver: every row and column is solved exactly by a small automaton dynamic program that knows which cells every completion fills, which it empties, and which it leaves open. Forced cells propagate with the forcing line as their reason. When a line becomes infeasible, the assignments that broke it (shrunk to a minimal set) form a conflict clause; 1-UIP analysis over the mixed implication graph learns a new clause, backjumps and asserts. Decisions come from lookahead probing — the most active cells are tried on both values, a conflicting probe is learned from on the spot, and the cell whose probes imply the most is branched on. VSIDS activities, phase saving, Luby restarts and learned-clause pruning keep the search focused, and line results are cached by exact cell pattern.

The run is budgeted by counted work, never by the clock, and every tie-break is by cell index, so two executions write the same bytes. A puzzle that exhausts its budget is answered with the best grid its line completions suggest, so every instance is always answered in format.

## Run it locally

```
mkdir -p out && MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22 only, no dependencies. Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`.
