// Nonogram solver, written from scratch (no baseline or public solver code used).
// Strategy:
//  1. Exact line solving by dynamic programming over block placements
//     (forward/backward feasibility), iterated row/column propagation.
//  2. Probing: try both values of unknown cells in the most constrained
//     lines; a value whose trial propagation contradicts is ruled out.
//  3. Search: branch on a whole line's placements (the line with the fewest
//     consistent placements, counted by a capped DP), recursing per placement.
// All limits are counted in work units (nodes / line solves / trials), never
// in wall-clock time, so two runs produce byte-identical output.
//
// Run as: node /bot/main.ts (Node 22, type stripping; plain JS, only
// node:fs / node:path). Reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR may
// override the directories (same convention as the kit starter).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Deterministic work budgets (counts, never time, so runs stay identical).
const MAX_NODES_PER_PUZZLE = 20000; // depth-first search nodes
const MAX_LINES_PER_PUZZLE = 750000; // line-solve calls per puzzle
const MAX_LINES_GLOBAL = 1100000; // line-solve calls across all 10 puzzles
const MAX_TRIALS_PER_NODE = 30000; // probing trials (cell or placement) per search node
const PROBE_STOP = 60; // deductions after which a cell-probing round stops early
const MAX_PLACEMENTS = 512; // cap when enumerating a line's placements
const COUNT_CAP = 513; // cap when counting a line's placements

let globalLineSolves = 0;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

class Solver {
  constructor(p) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h); // 0 unknown, 1 empty, 2 filled
    this.unknownTotal = p.w * p.h;
    this.rowUnk = new Int32Array(p.h).fill(p.w);
    this.colUnk = new Int32Array(p.w).fill(p.h);
    this.rowDirty = new Uint8Array(p.h).fill(1);
    this.colDirty = new Uint8Array(p.w).fill(1);
    this.work = []; // line ids: 0..h-1 rows, h..h+w-1 columns
    for (let y = 0; y < p.h; y++) this.work.push(y);
    for (let x = 0; x < p.w; x++) this.work.push(p.h + x);
    this.nodes = 0;
    this.lineSolves = 0;
    this.trials = 0;
    this.aborted = false;
    const maxN = Math.max(p.w, p.h);
    let maxK = 0;
    for (const c of p.rows) if (c.length > maxK) maxK = c.length;
    for (const c of p.cols) if (c.length > maxK) maxK = c.length;
    this.maxN = maxN;
    this.maxK = maxK;
    const W = maxN + 1;
    this.fwd = new Uint8Array((maxK + 1) * W);
    this.bwd = new Uint8Array((maxK + 1) * W);
    this.cnt = new Float64Array((maxK + 1) * W);
    this.line = new Int8Array(maxN);
    this.badE = new Int32Array(maxN + 1); // prefix count of FILLED cells
    this.badF = new Int32Array(maxN + 1); // prefix count of EMPTY cells
    this.forced = new Int8Array(maxN);
    this.diff = new Int32Array(maxN + 1);
    this.cellStamp = new Int32Array(p.w * p.h);
    this.stampId = 0;
    this.placeGrid = new Int8Array(maxN);
    this.placements = [];
  }

  // Fill this.fwd / this.bwd for one line and return 1 if at least one
  // placement of the clue is consistent with the known cells, else 0.
  // fwd[j][i]: first j blocks fit inside cells [0, i).
  // bwd[j][i]: last j blocks fit inside cells [i, n).
  computeDP(line, n, clue) {
    this.lineSolves++;
    globalLineSolves++;
    if (this.lineSolves > MAX_LINES_PER_PUZZLE || globalLineSolves > MAX_LINES_GLOBAL) {
      this.aborted = true;
      return 0;
    }
    const k = clue.length;
    const W = this.maxN + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const badE = this.badE;
    const badF = this.badF;
    badE[0] = 0;
    badF[0] = 0;
    for (let i = 0; i < n; i++) {
      badE[i + 1] = badE[i] + (line[i] === FILLED ? 1 : 0);
      badF[i + 1] = badF[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const fillable = (s, c) => badF[s + c] - badF[s] === 0;
    fwd[0] = 1;
    for (let i = 1; i <= n; i++) fwd[i] = badE[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      fwd[base] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) v = 1;
        if (!v) {
          const s = i - c;
          if (s >= 0 && badF[i] - badF[s] === 0) {
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (line[s - 1] !== FILLED && fwd[prev + s - 1]) {
              v = 1;
            }
          }
        }
        fwd[base + i] = v;
      }
    }
    if (!fwd[k * W + n]) return 0;
    bwd[n] = 1;
    for (let i = n - 1; i >= 0; i--) bwd[i] = badE[n] - badE[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[k - j];
      const base = j * W;
      const prev = (j - 1) * W;
      bwd[base + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) v = 1;
        if (!v) {
          const s = i;
          if (s + c <= n && badF[s + c] - badF[s] === 0) {
            if (s + c === n) {
              if (j === 1) v = 1;
            } else if (line[s + c] !== FILLED && bwd[prev + s + c + 1]) {
              v = 1;
            }
          }
        }
        bwd[base + i] = v;
      }
    }
    return 1;
  }

  // Solve one line exactly. Fills this.forced[0..n) with 0 (either possible),
  // 1 (must be empty), 2 (must be filled). Returns 1 if consistent, 0 if not.
  solveLine(line, n, clue) {
    const k = clue.length;
    const W = this.maxN + 1;
    if (!this.computeDP(line, n, clue)) return 0;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const badF = this.badF;
    const forced = this.forced;
    // canFill via feasible block starts, accumulated with a difference array:
    // a cell can be filled iff some block can start at a position covering it.
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const c = clue[j];
      for (let s = 0; s + c <= n; s++) {
        if (badF[s + c] - badF[s] !== 0) continue;
        if (s === 0) {
          if (j !== 0) continue;
        } else if (line[s - 1] === FILLED || !fwd[j * W + s - 1]) {
          continue;
        }
        const e = s + c;
        if (e === n) {
          if (j !== k - 1) continue;
        } else if (line[e] === FILLED || !bwd[(k - j - 1) * W + e + 1]) {
          continue;
        }
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      const canFill = run > 0 ? 1 : 0;
      let canEmpty = 0;
      if (line[p] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W + p] && bwd[(k - j) * W + p + 1]) {
            canEmpty = 1;
            break;
          }
        }
      }
      if (!canEmpty && !canFill) return 0; // contradiction
      forced[p] = canEmpty && canFill ? UNKNOWN : canEmpty ? EMPTY : FILLED;
    }
    return 1;
  }

  // Count a line's consistent placements, capped at COUNT_CAP.
  countPlacements(line, n, clue) {
    const k = clue.length;
    const W = this.maxN + 1;
    const cnt = this.cnt;
    const badE = this.badE;
    const badF = this.badF;
    badE[0] = 0;
    badF[0] = 0;
    for (let i = 0; i < n; i++) {
      badE[i + 1] = badE[i] + (line[i] === FILLED ? 1 : 0);
      badF[i + 1] = badF[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const fillable = (s, c) => badF[s + c] - badF[s] === 0;
    const cap = COUNT_CAP;
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) cnt[i] = badE[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      cnt[base] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = cnt[base + i - 1];
        const s = i - c;
        if (s >= 0 && fillable(s, c)) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (line[s - 1] !== FILLED) {
            v += cnt[prev + s - 1];
          }
        }
        cnt[base + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * W + n];
  }

  // Enumerate a line's consistent placements (after computeDP), up to cap.
  // Each placement is an Int8Array(n) of EMPTY/FILLED. Returns the array;
  // sets this.enumTruncated if more placements exist than the cap.
  enumeratePlacements(line, n, clue, cap) {
    const k = clue.length;
    const W = this.maxN + 1;
    const bwd = this.bwd;
    const badE = this.badE;
    const badF = this.badF;
    badE[0] = 0;
    badF[0] = 0;
    for (let i = 0; i < n; i++) {
      badE[i + 1] = badE[i] + (line[i] === FILLED ? 1 : 0);
      badF[i + 1] = badF[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const fillable = (s, c) => badF[s + c] - badF[s] === 0;
    const grid = this.placeGrid;
    for (let i = 0; i < n; i++) grid[i] = EMPTY;
    const out = [];
    let truncated = false;
    const rec = (j, pos) => {
      if (truncated) return;
      if (out.length >= cap) {
        truncated = true;
        return;
      }
      if (j === k) {
        // pos == n+1 when the last block ends exactly at n: no cells remain.
        if (pos <= n && badE[n] - badE[pos] !== 0) return; // known filled cell uncovered
        out.push(grid.slice(0, n));
        return;
      }
      const c = clue[j];
      for (let s = pos; s + c <= n; s++) {
        if (badE[s] - badE[pos] !== 0) continue; // gap cell known filled
        if (s > 0 && line[s - 1] === FILLED) continue; // separator before
        if (!fillable(s, c)) continue;
        const e = s + c;
        if (e === n) {
          if (j !== k - 1) continue;
        } else {
          if (line[e] === FILLED) continue; // separator after
          if (!bwd[(k - j - 1) * W + e + 1]) continue; // suffix must fit
        }
        for (let t = s; t < e; t++) grid[t] = FILLED;
        rec(j + 1, e + 1);
        for (let t = s; t < e; t++) grid[t] = EMPTY;
        if (truncated) return;
      }
    };
    rec(0, 0);
    this.enumTruncated = truncated;
    return out;
  }

  // Apply solveLine's forced values to a row; returns -1 contradiction,
  // 0 no change, 1 changed.
  applyRow(y) {
    const w = this.w;
    const line = this.line;
    for (let x = 0; x < w; x++) line[x] = this.grid[y * w + x];
    if (!this.solveLine(line, w, this.rows[y])) return -1;
    let changed = 0;
    const forced = this.forced;
    for (let x = 0; x < w; x++) {
      const f = forced[x];
      if (f !== UNKNOWN && line[x] === UNKNOWN) {
        this.grid[y * w + x] = f;
        this.unknownTotal--;
        this.rowUnk[y]--;
        this.colUnk[x]--;
        changed = 1;
        if (!this.colDirty[x]) {
          this.colDirty[x] = 1;
          this.work.push(this.h + x);
        }
      }
    }
    return changed;
  }

  applyCol(x) {
    const w = this.w;
    const h = this.h;
    const line = this.line;
    for (let y = 0; y < h; y++) line[y] = this.grid[y * w + x];
    if (!this.solveLine(line, h, this.cols[x])) return -1;
    let changed = 0;
    const forced = this.forced;
    for (let y = 0; y < h; y++) {
      const f = forced[y];
      if (f !== UNKNOWN && line[y] === UNKNOWN) {
        this.grid[y * w + x] = f;
        this.unknownTotal--;
        this.rowUnk[y]--;
        this.colUnk[x]--;
        changed = 1;
        if (!this.rowDirty[y]) {
          this.rowDirty[y] = 1;
          this.work.push(y);
        }
      }
    }
    return changed;
  }

  // Propagate to fixpoint. Returns 1 ok, 0 contradiction, -1 aborted.
  propagate() {
    while (this.work.length > 0) {
      const id = this.work.pop();
      let r;
      if (id < this.h) {
        if (!this.rowDirty[id]) continue;
        this.rowDirty[id] = 0;
        r = this.applyRow(id);
      } else {
        const x = id - this.h;
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        r = this.applyCol(x);
      }
      if (r === -1) return 0;
      if (this.aborted) return -1;
    }
    return 1;
  }

  snapshot() {
    return {
      grid: this.grid.slice(),
      unknownTotal: this.unknownTotal,
      rowUnk: this.rowUnk.slice(),
      colUnk: this.colUnk.slice(),
      rowDirty: this.rowDirty.slice(),
      colDirty: this.colDirty.slice(),
      work: this.work.slice(),
    };
  }

  restore(s) {
    this.grid.set(s.grid);
    this.unknownTotal = s.unknownTotal;
    this.rowUnk.set(s.rowUnk);
    this.colUnk.set(s.colUnk);
    this.rowDirty.set(s.rowDirty);
    this.colDirty.set(s.colDirty);
    this.work = s.work.slice();
  }

  setCell(y, x, val) {
    const idx = y * this.w + x;
    this.grid[idx] = val;
    this.unknownTotal--;
    this.rowUnk[y]--;
    this.colUnk[x]--;
    if (!this.rowDirty[y]) {
      this.rowDirty[y] = 1;
      this.work.push(y);
    }
    if (!this.colDirty[x]) {
      this.colDirty[x] = 1;
      this.work.push(this.h + x);
    }
  }

  // Trial: set one cell, propagate to fixpoint, then restore the snapshot.
  // Returns 1 if no contradiction, 0 if contradiction, -1 if aborted.
  trial(y, x, val) {
    this.trials++;
    const snap = this.snapshot();
    this.setCell(y, x, val);
    const pr = this.propagate();
    const r = pr === 1 ? 1 : pr === 0 ? 0 : -1;
    this.restore(snap);
    return r;
  }

  // Trial: apply a whole line placement, propagate, then restore.
  // Returns 1 if no contradiction, 0 if contradiction, -1 if aborted.
  trialPlacement(isRow, idx, placement) {
    this.trials++;
    const snap = this.snapshot();
    const n = isRow ? this.w : this.h;
    if (isRow) {
      for (let x = 0; x < n; x++) {
        if (this.grid[idx * this.w + x] === UNKNOWN) this.setCell(idx, x, placement[x]);
      }
    } else {
      for (let y = 0; y < n; y++) {
        if (this.grid[y * this.w + idx] === UNKNOWN) this.setCell(y, idx, placement[y]);
      }
    }
    const pr = this.propagate();
    const r = pr === 1 ? 1 : pr === 0 ? 0 : -1;
    this.restore(snap);
    return r;
  }

  // One placement-probing round: for lines with a small number of consistent
  // placements, trial each placement; keep the survivors and force the cells
  // they all agree on (or the whole line when only one survives).
  // Returns 1 if any deduction was applied, 0 if none, -1 on contradiction.
  probePlacementRound() {
    if (this.trials >= MAX_TRIALS_PER_NODE) return 0;
    const cands = [];
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnk[y] > 0) cands.push([this.rowUnk[y], 1, y]);
    }
    for (let x = 0; x < this.w; x++) {
      if (this.colUnk[x] > 0) cands.push([this.colUnk[x], 0, x]);
    }
    cands.sort((a, b) => a[0] - b[0]);
    const scored = [];
    for (const [, isRow, idx] of cands.slice(0, 40)) {
      const line = this.line;
      let n;
      let clue;
      if (isRow) {
        n = this.w;
        clue = this.rows[idx];
        for (let x = 0; x < n; x++) line[x] = this.grid[idx * this.w + x];
      } else {
        n = this.h;
        clue = this.cols[idx];
        for (let y = 0; y < n; y++) line[y] = this.grid[y * this.w + idx];
      }
      const count = this.countPlacements(line, n, clue);
      if (this.aborted) return -1;
      if (count >= 2 && count <= 64) scored.push([count, isRow, idx]);
    }
    scored.sort((a, b) => a[0] - b[0]);
    let made = 0;
    for (const [, isRow, idx] of scored.slice(0, 24)) {
      if (this.trials >= MAX_TRIALS_PER_NODE) break;
      const line = this.line;
      let n;
      let clue;
      if (isRow) {
        n = this.w;
        clue = this.rows[idx];
        for (let x = 0; x < n; x++) line[x] = this.grid[idx * this.w + x];
      } else {
        n = this.h;
        clue = this.cols[idx];
        for (let y = 0; y < n; y++) line[y] = this.grid[y * this.w + idx];
      }
      if (!this.computeDP(line, n, clue)) return -1;
      const placements = this.enumeratePlacements(line, n, clue, 64);
      if (this.aborted) return -1;
      if (placements.length < 2) continue;
      const survivors = [];
      for (const pl of placements) {
        const r = this.trialPlacement(isRow, idx, pl);
        if (r === -1) return -1;
        if (r === 1) survivors.push(pl);
        if (this.trials >= MAX_TRIALS_PER_NODE) break;
      }
      if (survivors.length === 0) return -1; // contradiction
      // Intersect survivors: cells equal in all of them are forced.
      let applied = 0;
      for (let i = 0; i < n; i++) {
        const v = survivors[0][i];
        let same = 1;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][i] !== v) {
            same = 0;
            break;
          }
        }
        if (!same) continue;
        if (isRow) {
          if (this.grid[idx * this.w + i] === UNKNOWN) {
            this.setCell(idx, i, v);
            applied = 1;
          }
        } else if (this.grid[i * this.w + idx] === UNKNOWN) {
          this.setCell(i, idx, v);
          applied = 1;
        }
      }
      if (applied) made = 1;
    }
    return made;
  }

  // One cell-probing round: trial both values of unknown cells, ordered by
  // how constrained their line is (fewest unknowns first), stopping after
  // PROBE_STOP deductions so re-propagation can compound them. A value whose
  // trial propagation contradicts is ruled out; if one value is ruled out,
  // the other is forced. Returns the number of deductions applied (0 if
  // none), or -1 on contradiction / abort.
  probeCells() {
    if (this.trials >= MAX_TRIALS_PER_NODE) return 0;
    this.stampId++;
    const lines = [];
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnk[y] > 0) lines.push([this.rowUnk[y], 1, y]);
    }
    for (let x = 0; x < this.w; x++) {
      if (this.colUnk[x] > 0) lines.push([this.colUnk[x], 0, x]);
    }
    lines.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const cells = [];
    const stamp = this.cellStamp;
    const id = this.stampId;
    for (const [, isRow, idx] of lines) {
      if (isRow) {
        for (let x = 0; x < this.w; x++) {
          const ci = idx * this.w + x;
          if (this.grid[ci] === UNKNOWN && stamp[ci] !== id) {
            stamp[ci] = id;
            cells.push([idx, x]);
          }
        }
      } else {
        for (let y = 0; y < this.h; y++) {
          const ci = y * this.w + idx;
          if (this.grid[ci] === UNKNOWN && stamp[ci] !== id) {
            stamp[ci] = id;
            cells.push([y, idx]);
          }
        }
      }
    }
    let made = 0;
    for (const [y, x] of cells) {
      if (made >= PROBE_STOP) break;
      if (this.trials >= MAX_TRIALS_PER_NODE) break;
      if (this.grid[y * this.w + x] !== UNKNOWN) continue;
      const rF = this.trial(y, x, FILLED);
      if (rF === -1) return -1;
      if (rF === 0) {
        const rE = this.trial(y, x, EMPTY);
        if (rE === -1) return -1;
        if (rE === 0) return -1; // both contradict
        this.setCell(y, x, EMPTY);
        made++;
        continue;
      }
      if (this.trials >= MAX_TRIALS_PER_NODE) break;
      const rE = this.trial(y, x, EMPTY);
      if (rE === -1) return -1;
      if (rE === 0) {
        this.setCell(y, x, FILLED);
        made++;
      }
    }
    return made;
  }

  // Choose the branch line: among the 12 lines with fewest unknowns, the one
  // with the fewest consistent placements (2..MAX_PLACEMENTS).
  // Returns {isRow, idx, placements} or null to fall back to single-cell.
  chooseBranchLine() {
    const cands = [];
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnk[y] > 0) cands.push([this.rowUnk[y], 1, y]);
    }
    for (let x = 0; x < this.w; x++) {
      if (this.colUnk[x] > 0) cands.push([this.colUnk[x], 0, x]);
    }
    cands.sort((a, b) => a[0] - b[0]);
    const top = cands.slice(0, 12);
    let best = null;
    for (const [, isRow, idx] of top) {
      const line = this.line;
      let n;
      let clue;
      if (isRow) {
        n = this.w;
        clue = this.rows[idx];
        for (let x = 0; x < n; x++) line[x] = this.grid[idx * this.w + x];
      } else {
        n = this.h;
        clue = this.cols[idx];
        for (let y = 0; y < n; y++) line[y] = this.grid[y * this.w + idx];
      }
      const count = this.countPlacements(line, n, clue);
      if (this.aborted) return null;
      if (count <= 1) continue;
      if (count > MAX_PLACEMENTS) continue;
      if (!best || count < best.count) {
        // Enumerate placements for this candidate (needs its DP).
        if (!this.computeDP(line, n, clue)) return null;
        const placements = this.enumeratePlacements(line, n, clue, MAX_PLACEMENTS);
        if (this.aborted) return null;
        if (placements.length < 2 || this.enumTruncated) continue;
        best = { isRow, idx, placements, count };
        if (count <= 2) break;
      }
    }
    return best;
  }

  // Pick the unknown cell on the line with the fewest unknowns (>0).
  pickCell() {
    let best = 1e9;
    let bestRow = -1;
    let bestCol = -1;
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnk[y] > 0 && this.rowUnk[y] < best) {
        best = this.rowUnk[y];
        bestRow = y;
        bestCol = -1;
      }
    }
    for (let x = 0; x < this.w; x++) {
      if (this.colUnk[x] > 0 && this.colUnk[x] < best) {
        best = this.colUnk[x];
        bestCol = x;
        bestRow = -1;
      }
    }
    if (bestRow >= 0) {
      for (let x = 0; x < this.w; x++) {
        if (this.grid[bestRow * this.w + x] === UNKNOWN) return [bestRow, x];
      }
    }
    if (bestCol >= 0) {
      for (let y = 0; y < this.h; y++) {
        if (this.grid[y * this.w + bestCol] === UNKNOWN) return [y, bestCol];
      }
    }
    return null;
  }

  // Depth-first search. Returns 1 solved, 0 failed/aborted.
  search(depth) {
    this.nodes++;
    if (this.nodes > MAX_NODES_PER_PUZZLE || depth > 4000) {
      this.aborted = true;
      return 0;
    }
    this.trials = 0;
    for (;;) {
      const pr = this.propagate();
      if (pr !== 1) return 0;
      if (this.unknownTotal === 0) return 1;
      if (this.trials >= MAX_TRIALS_PER_NODE) break;
      const dp = this.probePlacementRound();
      if (dp === -1) return 0;
      if (dp === 1) continue;
      if (this.trials >= MAX_TRIALS_PER_NODE) break;
      const d = this.probeCells();
      if (d === -1) return 0;
      if (d === 0) break;
    }
    if (this.unknownTotal === 0) return 1;
    // Branch on a whole line's placements when possible.
    const branch = this.chooseBranchLine();
    if (branch) {
      const snap = this.snapshot();
      const { isRow, idx, placements } = branch;
      const n = isRow ? this.w : this.h;
      for (const pl of placements) {
        this.restore(snap);
        if (isRow) {
          for (let x = 0; x < n; x++) {
            if (this.grid[idx * this.w + x] === UNKNOWN) this.setCell(idx, x, pl[x]);
          }
        } else {
          for (let y = 0; y < n; y++) {
            if (this.grid[y * this.w + idx] === UNKNOWN) this.setCell(y, idx, pl[y]);
          }
        }
        if (this.search(depth + 1)) return 1;
        if (this.aborted) return 0;
      }
      return 0;
    }
    // Fallback: single-cell branch.
    const cell = this.pickCell();
    if (!cell) return 1;
    const [y, x] = cell;
    const snap = this.snapshot();
    for (const val of [FILLED, EMPTY]) {
      this.restore(snap);
      this.setCell(y, x, val);
      if (this.search(depth + 1)) return 1;
      if (this.aborted) return 0;
    }
    return 0;
  }

  solve() {
    return this.search(0) === 1;
  }

  // Valid-format fallback: any unknown cell becomes empty.
  fallbackGrid() {
    const out = new Int8Array(this.grid.length);
    for (let i = 0; i < out.length; i++) out[i] = this.grid[i] === FILLED ? FILLED : EMPTY;
    return out;
  }

  toText(grid) {
    const lines = [];
    for (let y = 0; y < this.h; y++) {
      let s = '';
      for (let x = 0; x < this.w; x++) s += grid[y * this.w + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

const ids = readdirSync(I).sort();
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const solver = new Solver(p);
  const ok = solver.solve();
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`${id}: ok=${ok} aborted=${solver.aborted} nodes=${solver.nodes} lineSolves=${solver.lineSolves} unknownLeft=${solver.unknownTotal}`);
  }
  const grid = ok ? solver.grid : solver.fallbackGrid();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solver.toText(grid));
}
