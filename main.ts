// Nonogram solver — my own implementation (architecture: exact DP line solver,
// propagation to a fixed point, full probing, deterministic DFS; all budgets
// counted in units of work — line solves — never in wall-clock time, so two
// runs on the same set write byte-identical output).
//
// Reads /input/<id>/puzzle.txt for every id and writes /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row). Node 22, built-ins only, no network,
// no clock reads, no randomness. Plain JavaScript in a .ts file (erasable syntax).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

/** Parse puzzle.txt: "<width> <height>", then row clues, then column clues. */
export function parsePuzzle(text) {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/** The clues of one solved line (cells FILLED/EMPTY only). */
function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Whether a fully known grid satisfies every clue. */
export function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solver
// ---------------------------------------------------------------------------
// Scratch buffers reused across calls (single-threaded, sequential use only),
// so millions of line solves do not churn the allocator.
const scratch = {
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  emptyPre: new Int32Array(0),
  filledPre: new Int32Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  maxL: 0,
  maxK: 0,
};
function ensureScratch(L, k) {
  if (L <= scratch.maxL && k <= scratch.maxK) return;
  const nL = Math.max(L, scratch.maxL);
  const nK = Math.max(k, scratch.maxK);
  scratch.fwd = new Uint8Array((nK + 1) * (nL + 1));
  scratch.bwd = new Uint8Array((nK + 1) * (nL + 1));
  scratch.emptyPre = new Int32Array(nL + 1);
  scratch.filledPre = new Int32Array(nL + 1);
  scratch.canEmpty = new Uint8Array(nL);
  scratch.fillMark = new Int32Array(nL + 1);
  scratch.maxL = nL;
  scratch.maxK = nK;
}

/**
 * Solve one line exactly: `line` (UNKNOWN/FILLED/EMPTY) against `clue`.
 * Writes every cell all consistent placements agree on into `out` (other cells
 * stay UNKNOWN in `out`) and returns true; returns false when no placement fits.
 * `out` may alias `line` — the read of `line` happens through the prefix sums
 * and the fwd/bwd tables, which are computed before any write.
 */
export function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const { fwd, bwd, emptyPre, filledPre, canEmpty, fillMark } = scratch;
  const stride = L + 1;
  for (let i = 0; i < L; i++) {
    emptyPre[i + 1] = emptyPre[i] + (line[i] === EMPTY ? 1 : 0);
    filledPre[i + 1] = filledPre[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPre[b] - emptyPre[a] === 0;
  const noFilled = (a, b) => filledPre[b] - filledPre[a] === 0;
  // fwd[j * stride + i]: blocks 0..j-1 fit inside line[0..i). Note fwd[j][0] is
  // never written by the loop below, and the scratch buffers are reused across
  // calls, so the column must be zeroed explicitly (no block fits in 0 cells).
  for (let j = 1; j <= k; j++) fwd[j * stride] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * stride + L] !== 1) return false;
  // bwd[j * stride + i]: blocks j..k-1 fit inside line[i..L). bwd[j][L] is never
  // written by the loop below, so zero it explicitly (blocks j..k-1 cannot fit
  // in an empty suffix unless j === k).
  for (let j = 0; j < k; j++) bwd[j * stride + L] = 0;
  const kBase = k * stride;
  for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[kBase + e] === 1
          : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some placement leaves cell c empty.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * stride + c] === 1 && bwd[j * stride + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // fillMark: difference array of cells some placement fills.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * stride;
    const next = (j + 1) * stride;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[kBase + e] === 1
        : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!canFill) return false;
      out[c] = FILLED;
    } else if (!canFill && !canBeEmpty) {
      return false;
    } else {
      out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point
// ---------------------------------------------------------------------------
/**
 * Line-solve every dirty row/column until nothing moves. Mutates `grid`.
 * `budget` counts solveLine calls; exceeding it stops with status 'stuck'.
 * `dirtyRows`/`dirtyCols` seed which lines to (re)solve; default: all of them.
 */
export function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // Fully known line: cheap clue check for early contradiction pruning.
        if (!sameClue(lineClueOf(rowBuf), rows[y])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!sameClue(lineClueOf(colBuf), cols[x])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verifyGrid(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------
/** One trial: set `cell` to `value` on a copy, propagate from that row/column. */
function trial(puzzle, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[((cell / W) | 0)] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Full probing on `grid` (mutated): propagate, then try every unknown cell both
 * ways; a value that contradicts is ruled out, cells both trials agree on are
 * set; repeat whole passes until one moves nothing.
 */
export function probe(puzzle, grid, budget) {
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck') return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      if (work > budget) return { status: 'stuck', work };
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------------------------------------------------------------------------
// Deterministic DFS
// ---------------------------------------------------------------------------
/** Branch cell: first unknown cell of the row/column with the fewest unknowns. */
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/**
 * Depth-first search for one solution, starting from `start` (already
 * propagated/probed). `useProbe` settles each node with full probing instead of
 * plain propagation. Returns {solutions, work, complete}.
 */
function search(puzzle, budget, useProbe, start) {
  const { width: W, height: H } = puzzle;
  const solutions = [];
  let work = 0;
  let out = false;
  const settle = (grid, cell) => {
    let r;
    if (cell === undefined) {
      // Root: grid is already settled; propagate with nothing dirty is a no-op
      // that only confirms no unknown cell is left uncaught.
      r = propagate(puzzle, grid, budget - work, new Uint8Array(H), new Uint8Array(W));
    } else {
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[((cell / W) | 0)] = 1;
      dc[cell % W] = 1;
      r = useProbe
        ? probeFrom(puzzle, grid, budget - work, dr, dc)
        : propagate(puzzle, grid, budget - work, dr, dc);
    }
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid, cell) => {
    if (out || solutions.length >= 1) return;
    const status = settle(grid, cell);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solutions.push(grid);
      return;
    }
    const branch = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[branch] = v;
      visit(g, branch);
      if (out || solutions.length >= 1) return;
    }
  };
  visit(start.slice(), undefined);
  return { solutions, work, complete: !out };
}

/** Probing seeded from dirty lines (used to settle a DFS node). */
function probeFrom(puzzle, grid, budget, dirtyRows, dirtyCols) {
  let work = 0;
  const r = propagate(puzzle, grid, budget, dirtyRows, dirtyCols);
  work += r.work;
  if (r.status !== 'stuck') return { status: r.status, work };
  // Reuse the full probing loop on the already-propagated grid.
  const p = probe(puzzle, grid, budget - work);
  work += p.work;
  return { status: p.status, work };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver
// ---------------------------------------------------------------------------
/** Work budget for one puzzle, scaled by its size (deterministic). Units are
 * solveLine-equivalents (a BP line-DP counts 50); sized so a big-tier puzzle
 * fits one BP run plus a recovery, while a hopeless puzzle cannot eat the
 * whole set's wall. The global pool in main() is the hard stop. */
function budgetFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  return 300000 + cells * 600;
}

/**
 * Solve one puzzle: propagate -> probe (small unknown counts only) -> DFS
 * (small unknown counts only) -> BP + decimation with recovery -> last-resort
 * DFS from the pre-BP grid.
 */
export function solvePuzzle(puzzle, budget = budgetFor(puzzle)) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status === 'solved') return { status: 'solved', grid, work };
  if (r.status === 'contradiction') return { status: 'contradiction', grid: null, work };
  // Probing is decisive when few cells are left, and nearly useless (but
  // expensive) on a near-empty big grid — skip it there and let BP work.
  if (countUnknown(grid) <= 1000) {
    r = probe(puzzle, grid, Math.min(budget - work, 200000));
    work += r.work;
    if (r.status === 'solved') return { status: 'solved', grid, work };
    if (r.status === 'contradiction') return { status: 'contradiction', grid: null, work };
  }
  if (countUnknown(grid) <= 600) {
    const s = search(puzzle, Math.min(budget - work, 400000), false, grid);
    work += s.work;
    if (s.solutions.length > 0) return { status: 'solved', grid: s.solutions[0], work };
    if (s.complete) return { status: 'contradiction', grid: null, work };
  }
  const preBP = grid.slice();
  const bpRes = solveWithBPRecovery(puzzle, grid, budget - work);
  work += bpRes.work;
  if (bpRes.status === 'solved') return { status: 'solved', grid: bpRes.grid, work };
  // Last resort: DFS with probing at the nodes, from the pre-BP grid — a
  // lottery ticket, so it gets only a small slice of the remaining budget.
  const s2 = search(puzzle, Math.min(budget - work, 150000), true, preBP);
  work += s2.work;
  if (s2.solutions.length > 0) return { status: 'solved', grid: s2.solutions[0], work };
  return { status: 'stuck', grid: null, work };
}

/** Best-effort grid when the search gives up: propagate, unknowns become EMPTY. */
function fallbackGrid(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, 100000);
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function gridToText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Runner: one run over the whole set
// ---------------------------------------------------------------------------
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // One wall budget for the whole set, in solveLine-equivalent work units
  // (1 unit ~= 3us here). Puzzles run smallest-first (id order is tier order),
  // each taking at most its own cap and at most what the pool still holds, so
  // one hopeless puzzle can cost at most its own instance — never the run.
  // 8,000,000 units is ~20s on this machine, leaving margin under the 60s
  // wall on a slower grader.
  let pool = 8000000;
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    let puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    let grid = null;
    const allowance = Math.min(budgetFor(puzzle), pool);
    if (allowance > 1000) {
      try {
        const res = solvePuzzle(puzzle, allowance);
        pool -= res.work;
        if (pool < 0) pool = 0;
        if (res.status === 'solved' && res.grid) grid = res.grid;
      } catch {
        grid = null;
      }
    }
    if (!grid) grid = fallbackGrid(puzzle);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridToText(puzzle, grid));
  }
}


// ---------------------------------------------------------------------------
// Belief propagation + decimation (for puzzles where line solving and probing
// leave most cells unknown: the 60-70 tier). Weighted line DP in the log
// domain gives per-cell posterior log-odds under the uniform distribution over
// valid placements, weighted by incoming messages; the most polarized cells
// are decimated, messages re-run, and the loop repeats. All budgets are
// counted in work units (line-DP calls), never wall time.
// ---------------------------------------------------------------------------
const NEG_INF = -1e100;
function logAddExp(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Scratch for the weighted line DP (reused; single-threaded, sequential use).
const bpScratch = {
  fwd: new Float64Array(0),
  bwd: new Float64Array(0),
  preW: new Float64Array(0),
  preNoFill: new Int32Array(0),
  preNoEmpty: new Int32Array(0),
  wBuf: new Float64Array(0),
  maxL: 0,
  maxK: 0,
};
function ensureBpScratch(L, k) {
  if (L <= bpScratch.maxL && k <= bpScratch.maxK) return;
  const nL = Math.max(L, bpScratch.maxL);
  const nK = Math.max(k, bpScratch.maxK);
  bpScratch.fwd = new Float64Array((nK + 1) * (nL + 1));
  bpScratch.bwd = new Float64Array((nK + 1) * (nL + 1));
  bpScratch.preW = new Float64Array(nL + 1);
  bpScratch.preNoFill = new Int32Array(nL + 1);
  bpScratch.preNoEmpty = new Int32Array(nL + 1);
  bpScratch.wBuf = new Float64Array(nL);
  bpScratch.maxL = nL;
  bpScratch.maxK = nK;
}

/**
 * Posterior log-odds per cell for one line under the placement distribution
 * weighted by `ll` (log-odds for FILLED from the other direction).
 * `known[i]`: UNKNOWN/FILLED/EMPTY — hard constraints. Returns Float64Array(L)
 * of posterior log-odds (clamped to +/-30), or null on contradiction.
 * Validated against brute-force enumeration on 3000 random small lines.
 */
export function linePosteriors(known, clue, ll) {
  const L = known.length;
  const k = clue.length;
  ensureBpScratch(L, k);
  const { fwd, bwd, preW, preNoFill, preNoEmpty, wBuf } = bpScratch;
  const stride = L + 1;
  for (let i = 0; i < L; i++) {
    wBuf[i] = known[i] === UNKNOWN ? ll[i] : 0;
    preNoFill[i + 1] = preNoFill[i] + (known[i] === EMPTY ? 1 : 0);
    preNoEmpty[i + 1] = preNoEmpty[i] + (known[i] === FILLED ? 1 : 0);
  }
  preW[0] = 0;
  for (let i = 0; i < L; i++) preW[i + 1] = preW[i] + wBuf[i];
  const blockOk = (s, e) => preNoFill[e] - preNoFill[s] === 0;
  const rangeEmptyOk = (a, b) => preNoEmpty[b] - preNoEmpty[a] === 0;
  // fwd[j*stride+i]: log total weight of placing first j blocks in [0,i).
  for (let i = 0; i <= L; i++) fwd[i] = rangeEmptyOk(0, i) ? 0 : NEG_INF;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    fwd[base] = NEG_INF;
    for (let i = 1; i <= L; i++) {
      let v = NEG_INF;
      if (known[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && blockOk(s, i)) {
        let c = preW[i] - preW[s];
        if (j === 1) c += fwd[s];
        else if (s >= 1 && known[s - 1] !== FILLED) c += fwd[prev + s - 1];
        else c = NEG_INF;
        v = logAddExp(v, c);
      }
      fwd[base + i] = v;
    }
  }
  const logZ = fwd[k * stride + L];
  if (logZ === NEG_INF) return null;
  // bwd[j*stride+i]: log total weight of placing blocks j..k-1 in [i,L).
  const kBase = k * stride;
  for (let i = 0; i <= L; i++) bwd[kBase + i] = rangeEmptyOk(i, L) ? 0 : NEG_INF;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    bwd[base + L] = NEG_INF;
    for (let i = L - 1; i >= 0; i--) {
      let v = NEG_INF;
      if (known[i] !== FILLED) v = bwd[base + i + 1];
      const e = i + len;
      if (e <= L && blockOk(i, e)) {
        let c = preW[e] - preW[i];
        if (j === k - 1) c += bwd[kBase + e];
        else if (e < L && known[e] !== FILLED) c += bwd[next + e + 1];
        else c = NEG_INF;
        v = logAddExp(v, c);
      }
      bwd[base + i] = v;
    }
  }
  // Posterior per cell. A cell is either filled or empty in every placement,
  // so P(filled) = 1 - P(empty); only the empty side needs the forward-backward
  // sum (over j = blocks placed before the cell). This replaces the
  // placement-covering loop (the hot spot) with one short sum per cell.
  const post = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (known[c] !== UNKNOWN) {
      post[c] = known[c] === FILLED ? 30 : -30;
      continue;
    }
    let logEmpty = NEG_INF;
    if (known[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * stride + c];
        const b = bwd[j * stride + c + 1];
        if (a > -1e90 && b > -1e90) logEmpty = logAddExp(logEmpty, a + b);
      }
    }
    const logPe = logEmpty - logZ;
    let odds;
    if (logPe >= -1e-12) odds = -30;
    else {
      const pe = Math.exp(logPe);
      const pf = 1 - pe;
      odds = pf <= 0 ? -30 : Math.log(pf) - logPe;
    }
    if (odds > 30) odds = 30;
    if (odds < -30) odds = -30;
    post[c] = odds;
  }
  return post;
}

/**
 * BP + decimation on `grid` (mutated). Returns {status, grid, work, rounds,
 * decimated, checkpoints, batches} where checkpoints[r] is the grid snapshot
 * after round r (checkpoints[0] = pre-decimation grid) and batches[r] the
 * cells decimated in round r+1. `blacklist` holds cells never to decimate.
 */
export function solveBP(puzzle, grid, budget, blacklist = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const MAX_SWEEPS = 15;
  const THRESHOLD = 2.5;
  const MAX_PER_ROUND = 150;
  const MAX_ROUNDS = 40;
  const DAMPING = 0.5;
  let work = 0;
  const rowOut = new Float64Array(W * H);
  const colOut = new Float64Array(W * H);
  const rowKnown = new Int8Array(W);
  const colKnown = new Int8Array(H);
  const ll = new Float64Array(70);
  const decimated = [];
  const checkpoints = [grid.slice()];
  const batches = [];
  let rounds = 0;
  for (; rounds < MAX_ROUNDS; rounds++) {
    if (work > budget) break;
    let maxDelta = 0;
    for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
      maxDelta = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          rowKnown[x] = grid[y * W + x];
          ll[x] = colOut[y * W + x];
        }
        const post = linePosteriors(rowKnown, rows[y], ll);
        if (post === null) return { status: 'contradiction', grid, work, rounds, decimated, checkpoints, batches };
        for (let x = 0; x < W; x++) {
          const msg = post[x] - colOut[y * W + x];
          const nv = DAMPING * rowOut[y * W + x] + (1 - DAMPING) * msg;
          const d = Math.abs(nv - rowOut[y * W + x]);
          if (d > maxDelta) maxDelta = d;
          rowOut[y * W + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          colKnown[y] = grid[y * W + x];
          ll[y] = rowOut[y * W + x];
        }
        const post = linePosteriors(colKnown, cols[x], ll);
        if (post === null) return { status: 'contradiction', grid, work, rounds, decimated, checkpoints, batches };
        for (let y = 0; y < H; y++) {
          const msg = post[y] - rowOut[y * W + x];
          const nv = DAMPING * colOut[y * W + x] + (1 - DAMPING) * msg;
          const d = Math.abs(nv - colOut[y * W + x]);
          if (d > maxDelta) maxDelta = d;
          colOut[y * W + x] = nv;
        }
      }
      // One sweep costs (H+W) weighted line-DP calls; a line-DP costs roughly
      // 50x a plain line solve, so work is counted in solveLine-equivalent
      // units to keep wall time proportional to the budget everywhere.
      work += (H + W) * 50;
      if (work > budget) break;
      if (maxDelta < 0.05) break;
    }
    const cands = [];
    let unk = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      if (blacklist && blacklist.has(i)) continue;
      const b = rowOut[i] + colOut[i];
      if (Math.abs(b) >= THRESHOLD) cands.push([Math.abs(b), i, b]);
    }
    if (cands.length === 0) break;
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const take = cands.slice(0, MAX_PER_ROUND);
    const backup = grid.slice();
    for (const [, i, b] of take) grid[i] = b > 0 ? FILLED : EMPTY;
    const r = propagate(puzzle, grid, budget - work);
    work += r.work;
    if (r.status === 'solved') {
      const batch = take.map(([abs, i, b]) => ({ cell: i, value: b > 0 ? FILLED : EMPTY, conf: abs, round: rounds }));
      decimated.push(...batch);
      batches.push(batch);
      checkpoints.push(grid.slice());
      return { status: 'solved', grid, work, rounds: rounds + 1, decimated, checkpoints, batches };
    }
    if (r.status === 'contradiction') {
      grid.set(backup);
      const [, i, b] = take[0];
      grid[i] = b > 0 ? FILLED : EMPTY;
      const r2 = propagate(puzzle, grid, budget - work);
      work += r2.work;
      if (r2.status === 'solved') {
        const batch = [{ cell: i, value: b > 0 ? FILLED : EMPTY, conf: Math.abs(b), round: rounds }];
        decimated.push(...batch);
        batches.push(batch);
        checkpoints.push(grid.slice());
        return { status: 'solved', grid, work, rounds: rounds + 1, decimated, checkpoints, batches };
      }
      if (r2.status === 'contradiction') {
        grid.set(backup);
        return { status: 'stuck', grid, work, rounds: rounds + 1, decimated, checkpoints, batches };
      }
      const batch = [{ cell: i, value: b > 0 ? FILLED : EMPTY, conf: Math.abs(b), round: rounds }];
      decimated.push(...batch);
      batches.push(batch);
      checkpoints.push(grid.slice());
    } else {
      const batch = take.map(([abs, i, b]) => ({ cell: i, value: b > 0 ? FILLED : EMPTY, conf: abs, round: rounds }));
      decimated.push(...batch);
      batches.push(batch);
      checkpoints.push(grid.slice());
    }
  }
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  return { status: unk === 0 ? 'solved' : 'stuck', grid, work, rounds, unkLeft: unk, decimated, checkpoints, batches };
}

// ---------------------------------------------------------------------------
// Finish + recovery around BP
// ---------------------------------------------------------------------------
function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Finish phase on a COPY of `grid`: probe, then DFS. Never mutates the input
 * (a failed probe can leave wrong cells behind, so callers must not reuse the
 * grid they pass in). Returns {status, grid, work}.
 */
function finishSolve(puzzle, gridIn, budget) {
  const grid = gridIn.slice();
  let work = 0;
  const r = probe(puzzle, grid, budget);
  work += r.work;
  if (r.status === 'solved') return { status: 'solved', grid, work };
  if (r.status === 'contradiction') return { status: 'contradiction', grid: null, work };
  const s = search(puzzle, budget - work, false, grid);
  work += s.work;
  if (s.solutions.length > 0) return { status: 'solved', grid: s.solutions[0], work };
  return { status: s.complete ? 'contradiction' : 'stuck', grid: null, work };
}

/**
 * Recovery after a BP run whose finish phase proved contradiction: find the
 * decimation round that introduced the inconsistency (binary search over the
 * checkpoints with probe as the test — probe never contradicts a satisfiable
 * grid, and adding constraints preserves contradiction), isolate culprit
 * cells inside that round's batch, blacklist them, and resume from the
 * checkpoint before that round. Returns {ok, blacklist, base, work}.
 */
function recoverBP(puzzle, bp, budget) {
  let work = 0;
  const { checkpoints, batches } = bp;
  const R = batches.length;
  const blacklist = new Set();
  if (R === 0) return { ok: false, blacklist, base: null, work };
  const probeBudget = Math.min(budget, 1000000);
  const probeStatus = (g) => {
    const r = probe(puzzle, g.slice(), probeBudget);
    work += r.work;
    return r.status;
  };
  // Case P: the final grid itself probe-contradicts — binary-search the round.
  if (probeStatus(checkpoints[R]) === 'contradiction') {
    let lo = 0; // probe(checkpoints[lo]) is clean
    let hi = R; // probe(checkpoints[hi]) contradicts
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (probeStatus(checkpoints[mid]) === 'contradiction') hi = mid;
      else lo = mid;
      if (work > budget) return { ok: false, blacklist, base: null, work };
    }
    const rStar = hi; // round rStar's batch introduced the contradiction
    const batch = batches[rStar - 1];
    const baseGrid = checkpoints[rStar - 1];
    const culprits = [];
    if (countUnknown(baseGrid) <= 800 && batch.length <= 200) {
      // Isolate single culprits: re-apply the batch minus one cell; if probe
      // no longer contradicts, that cell is a culprit.
      const ordered = [...batch].sort((a, b) => a.conf - b.conf || a.cell - b.cell);
      for (const d of ordered) {
        const g = baseGrid.slice();
        for (const c of batch) if (c.cell !== d.cell) g[c.cell] = c.value;
        const r = propagate(puzzle, g, probeBudget);
        work += r.work;
        if (r.status === 'contradiction') continue;
        if (r.status === 'solved') return { ok: true, blacklist, base: baseGrid.slice(), work, solvedGrid: g };
        if (probeStatus(g) !== 'contradiction') culprits.push(d);
        if (work > budget) return { ok: false, blacklist, base: null, work };
      }
    }
    const drop = culprits.length > 0 ? culprits : batch;
    for (const d of drop) blacklist.add(d.cell);
    return { ok: true, blacklist, base: baseGrid.slice(), work };
  }
  // Case D: finish contradicted via DFS, not probe — blame the last batch.
  const lastBatch = batches[R - 1];
  for (const d of lastBatch) blacklist.add(d.cell);
  return { ok: true, blacklist, base: checkpoints[R - 1].slice(), work };
}

/** BP + finish, with up to 2 recovery attempts on contradiction. Recovery is
 * only attempted when BP got close (few unknowns left): when BP stalls with
 * thousands of unknowns, its beliefs never polarized and re-running it is a
 * waste of the set's wall — fail fast instead. */
function solveWithBPRecovery(puzzle, startGrid, budget) {
  let work = 0;
  let blacklist = new Set();
  let base = startGrid.slice();
  for (let attempt = 0; attempt < 3; attempt++) {
    const g = base.slice();
    const bp = solveBP(puzzle, g, budget - work, blacklist);
    work += bp.work;
    if (bp.status === 'solved') return { status: 'solved', grid: g, work };
    if (work > budget) return { status: 'stuck', grid: null, work };
    const fin = finishSolve(puzzle, g, budget - work);
    work += fin.work;
    if (fin.status === 'solved') return { status: 'solved', grid: fin.grid, work };
    if (fin.status === 'stuck') return { status: 'stuck', grid: null, work };
    if (attempt === 2) break;
    // Recovery only when BP got close; otherwise the beliefs never polarized.
    const unkLeft = bp.unkLeft !== undefined ? bp.unkLeft : countUnknown(g);
    if (unkLeft > 400) break;
    const rec = recoverBP(puzzle, bp, budget - work);
    work += rec.work;
    if (rec.solvedGrid) return { status: 'solved', grid: rec.solvedGrid, work };
    if (!rec.ok) break;
    for (const c of rec.blacklist) blacklist.add(c);
    base = rec.base;
    if (work > budget) return { status: 'stuck', grid: null, work };
  }
  return { status: 'stuck', grid: null, work };
}

// Entry point — kept at the end of the file so every declaration above (in
// particular the BP scratch buffers) is initialized before main() runs.
const isMain = process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();
