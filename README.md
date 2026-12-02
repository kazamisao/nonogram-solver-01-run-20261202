# Nonogram Solver

A deterministic nonogram solver for the make.fun competition
`nonogram-solver-01-run-20261202`. One program answers all 10 instances of a
set in a single run: `node main.ts` reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).

## How it works

1. **Exact line solving** — forward/backward DP over each row/column clue,
   propagated to a fixed point with dirty-line tracking.
2. **Full probing** — every unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are set.
3. **Belief propagation + decimation** — for the large tier, where line solving
   and probing leave the grid almost empty: a log-domain forward-backward pass
   gives per-cell posterior log-odds under the uniform distribution over valid
   placements; the most polarized cells are fixed, messages re-run, and the
   loop repeats. If the finish phase proves a contradiction, the decimation
   round that introduced it is found by binary search over checkpoints, the
   culprit cells are blacklisted, and BP resumes from the earlier checkpoint.
4. **Deterministic DFS** — depth-first search with propagation at each node
   finishes the remaining cells.

All budgets are counted in units of work (line solves; a BP line-DP counts
50), never in wall-clock time, so two runs on the same set write
byte-identical output. No network, no clock reads, no randomness, no
dependencies — Node 22 built-ins only.

## Local check

```
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot . --driver process
```

Practice set: score 1,000,000, deterministic, ~15 s wall on this machine.

## License

MIT — see LICENSE.
