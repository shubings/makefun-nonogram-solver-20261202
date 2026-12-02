// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Method: a CDCL search over the cells, with the nonogram's own line solver
// as its theory propagator. Every row and column is solved exactly by a small
// automaton dynamic program that knows, for each cell, whether every
// completion of the line fills it, every completion empties it, or both
// occur; those forced cells are implications whose reason is the line that
// forced them. When a line becomes infeasible, the assignments that broke it
// (shrunk to a minimal set) form a conflict clause; 1-UIP analysis over the
// mixed implication graph (line reasons and learned-clause reasons) learns a
// new clause, backjumps, and asserts. VSIDS activities, phase saving, Luby
// restarts and periodic learned-clause pruning keep the search focused. The
// run is budgeted by counted work, never by the clock, and every tie-break is
// by cell index, so two executions write the same bytes. A puzzle that
// exhausts its budget is answered with the best grid its line completions
// suggest, keeping every instance answered in format.
//
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work accounting: one unit is roughly one DP state-step. Calibrated so the
// whole set finishes far inside the 60 s wall on a slow sandbox CPU.
let workUsed = 0;
const TOTAL_WORK_BUDGET = 800_000_000;
const DEBUG = false;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  text: string;
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
    text,
  };
}

// Deterministic PRNG (xoshiro128** over a splitmix-seeded state), seeded from
// the puzzle text so a run depends only on its input.
function makeRng(seedText: string, salt: number): () => number {
  let h1 = 0x811c9dc5 ^ salt;
  let h2 = 0x01000193 ^ (salt * 0x9e3779b9);
  for (let i = 0; i < seedText.length; i++) {
    const c = seedText.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  const s = new Uint32Array(4);
  let z = (h1 >>> 0) + 0x9e3779b9;
  const next32 = (): number => {
    z = (z + 0x9e3779b9) >>> 0;
    let x = z;
    x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
    return (x ^ (x >>> 16)) >>> 0;
  };
  s[0] = next32() ^ (h2 >>> 0);
  s[1] = next32();
  s[2] = next32();
  s[3] = next32();
  const rotl = (x: number, k: number): number => ((x << k) | (x >>> (32 - k))) >>> 0;
  return () => {
    const result = rotl(Math.imul(s[1]!, 5), 7);
    const out = Math.imul(result, 9) >>> 0;
    const t = (s[1]! << 9) >>> 0;
    s[2] = (s[2]! ^ s[0]!) >>> 0;
    s[3] = (s[3]! ^ s[1]!) >>> 0;
    s[1] = (s[1]! ^ s[2]!) >>> 0;
    s[0] = (s[0]! ^ s[3]!) >>> 0;
    s[2] = (s[2]! ^ t) >>> 0;
    s[3] = rotl(s[3]!, 11);
    return out / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Line automaton: state (run j, progress t). (j, 0) = between runs;
// (j, runs[j]) = run complete, gap or end must follow; (k, 0) = all placed.
// ---------------------------------------------------------------------------

interface Automaton {
  states: number;
  transF: Int32Array;
  transE: Int32Array;
  accept: Uint8Array;
  // Word-bitset form (3 words, states <= 72): filled transition is +1 from
  // fillSrc states; empty keeps emptySelf states and moves complete +1.
  fillSrc: Uint32Array;
  emptySelf: Uint32Array;
  complete: Uint32Array;
  acceptMask: Uint32Array;
}

function buildAutomaton(runs: number[]): Automaton {
  const k = runs.length;
  const offset = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) offset[j + 1] = offset[j]! + runs[j]! + 1;
  const S = offset[k]! + 1;
  const FINAL = S - 1;
  const transF = new Int32Array(S).fill(-1);
  const transE = new Int32Array(S).fill(-1);
  const fillSrc = new Uint32Array(3);
  const emptySelf = new Uint32Array(3);
  const complete = new Uint32Array(3);
  const setBit = (m: Uint32Array, s: number): void => {
    m[s >> 5] = m[s >> 5]! | (1 << (s & 31));
  };
  for (let j = 0; j < k; j++) {
    const r = runs[j]!;
    for (let t = 0; t <= r; t++) {
      const s = offset[j]! + t;
      if (t < r) {
        transF[s] = s + 1;
        setBit(fillSrc, s);
      }
      if (t === 0) {
        transE[s] = s;
        setBit(emptySelf, s);
      }
      if (t === r) {
        transE[s] = j + 1 < k ? offset[j + 1]! : FINAL;
        setBit(complete, s);
      }
    }
  }
  transE[FINAL] = FINAL;
  setBit(emptySelf, FINAL);
  const accept = new Uint8Array(S);
  accept[FINAL] = 1;
  if (k > 0) accept[offset[k - 1]! + runs[k - 1]!] = 1;
  const acceptMask = new Uint32Array(3);
  setBit(acceptMask, FINAL);
  if (k > 0) setBit(acceptMask, offset[k - 1]! + runs[k - 1]!);
  return { states: S, transF, transE, accept, fillSrc, emptySelf, complete, acceptMask };
}

let bitsF = new Uint32Array(0);
let bitsB = new Uint32Array(0);

// Word-bitset line solve: feasibility plus forced cells as [pos, value, ...].
function solveLineBits(cells: Int8Array, auto: Automaton): { ok: boolean; forced: Int32Array } {
  const n = cells.length;
  workUsed += n * 4;
  if (bitsF.length < (n + 1) * 3) {
    bitsF = new Uint32Array((n + 1) * 3);
    bitsB = new Uint32Array((n + 1) * 3);
  }
  const F = bitsF;
  const B = bitsB;
  F.fill(0, 0, (n + 1) * 3);
  B.fill(0, 0, (n + 1) * 3);
  F[0] = 1;
  const fs = auto.fillSrc;
  const es = auto.emptySelf;
  const cp = auto.complete;
  for (let i = 0; i < n; i++) {
    const c = cells[i]!;
    const b = i * 3;
    const nx = (i + 1) * 3;
    const c0 = F[b]!;
    const c1 = F[b + 1]!;
    const c2 = F[b + 2]!;
    let n0 = 0;
    let n1 = 0;
    let n2 = 0;
    if (c !== EMPTY) {
      const a0 = c0 & fs[0]!;
      const a1 = c1 & fs[1]!;
      const a2 = c2 & fs[2]!;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
    }
    if (c !== FILLED) {
      n0 |= c0 & es[0]!;
      n1 |= c1 & es[1]!;
      n2 |= c2 & es[2]!;
      const a0 = c0 & cp[0]!;
      const a1 = c1 & cp[1]!;
      const a2 = c2 & cp[2]!;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
    }
    F[nx] = n0;
    F[nx + 1] = n1;
    F[nx + 2] = n2;
    if ((n0 | n1 | n2) === 0) return { ok: false, forced: new Int32Array(0) };
  }
  const am = auto.acceptMask;
  B[n * 3] = F[n * 3]! & am[0]!;
  B[n * 3 + 1] = F[n * 3 + 1]! & am[1]!;
  B[n * 3 + 2] = F[n * 3 + 2]! & am[2]!;
  if ((B[n * 3]! | B[n * 3 + 1]! | B[n * 3 + 2]!) === 0) return { ok: false, forced: new Int32Array(0) };
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i]!;
    const b = i * 3;
    const nx = (i + 1) * 3;
    const b0 = B[nx]!;
    const b1 = B[nx + 1]!;
    const b2 = B[nx + 2]!;
    // Preimage of B[i+1] under one step: shift right by 1 for +1 transitions.
    const r0 = (b0 >>> 1) | (b1 << 31);
    const r1 = (b1 >>> 1) | (b2 << 31);
    const r2 = b2 >>> 1;
    let p0 = 0;
    let p1 = 0;
    let p2 = 0;
    if (c !== EMPTY) {
      p0 |= r0 & fs[0]!;
      p1 |= r1 & fs[1]!;
      p2 |= r2 & fs[2]!;
    }
    if (c !== FILLED) {
      p0 |= (b0 & es[0]!) | (r0 & cp[0]!);
      p1 |= (b1 & es[1]!) | (r1 & cp[1]!);
      p2 |= (b2 & es[2]!) | (r2 & cp[2]!);
    }
    B[b] = F[b]! & p0;
    B[b + 1] = F[b + 1]! & p1;
    B[b + 2] = F[b + 2]! & p2;
  }
  const forced: number[] = [];
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const b = i * 3;
    const nx = (i + 1) * 3;
    const c0 = F[b]!;
    const c1 = F[b + 1]!;
    const c2 = F[b + 2]!;
    const b0 = B[nx]!;
    const b1 = B[nx + 1]!;
    const b2 = B[nx + 2]!;
    const a0 = c0 & fs[0]!;
    const a1 = c1 & fs[1]!;
    const a2 = c2 & fs[2]!;
    const canF = ((a0 << 1) & b0) | (((a1 << 1) | (a0 >>> 31)) & b1) | (((a2 << 1) | (a1 >>> 31)) & b2);
    const d0 = c0 & cp[0]!;
    const d1 = c1 & cp[1]!;
    const d2 = c2 & cp[2]!;
    const canE = ((c0 & es[0]!) & b0) | ((c1 & es[1]!) & b1) | ((c2 & es[2]!) & b2) | ((d0 << 1) & b0) | (((d1 << 1) | (d0 >>> 31)) & b1) | (((d2 << 1) | (d1 >>> 31)) & b2);
    if (canF === 0 && canE === 0) return { ok: false, forced: new Int32Array(0) };
    if (canF !== 0 && canE === 0) forced.push(i, FILLED);
    else if (canE !== 0 && canF === 0) forced.push(i, EMPTY);
  }
  return { ok: true, forced: Int32Array.from(forced) };
}

let scratchF = new Uint8Array(0);
let scratchB = new Uint8Array(0);
let scratchCF = new Float64Array(0);
let scratchCB = new Float64Array(0);
function ensureScratch(size: number): void {
  if (scratchF.length < size) {
    scratchF = new Uint8Array(size);
    scratchB = new Uint8Array(size);
    scratchCF = new Float64Array(size);
    scratchCB = new Float64Array(size);
  }
}

let scratchActive = new Int32Array(0);
let scratchActiveCount = new Int32Array(0);

// Reachability DP over active states only; false when no completion exists.
// Fills scratchF/scratchB and the per-position active-state lists.
function lineReach(cells: Int8Array, auto: Automaton): boolean {
  const n = cells.length;
  const S = auto.states;
  ensureScratch((n + 1) * S);
  if (scratchActive.length < (n + 1) * S) scratchActive = new Int32Array((n + 1) * S);
  if (scratchActiveCount.length < n + 1) scratchActiveCount = new Int32Array(n + 1);
  const F = scratchF;
  const B = scratchB;
  const act = scratchActive;
  const actN = scratchActiveCount;
  F.fill(0, 0, (n + 1) * S);
  B.fill(0, 0, (n + 1) * S);
  F[0] = 1;
  act[0] = 0;
  actN[0] = 1;
  let work = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i]!;
    const base = i * S;
    const next = (i + 1) * S;
    let cnt = 0;
    const prevCount = actN[i]!;
    work += prevCount;
    for (let ai = 0; ai < prevCount; ai++) {
      const s = act[base + ai]!;
      if (c !== EMPTY) {
        const ns = auto.transF[s]!;
        if (ns >= 0 && !F[next + ns]) {
          F[next + ns] = 1;
          act[next + cnt++] = ns;
        }
      }
      if (c !== FILLED) {
        const ns = auto.transE[s]!;
        if (ns >= 0 && !F[next + ns]) {
          F[next + ns] = 1;
          act[next + cnt++] = ns;
        }
      }
    }
    actN[i + 1] = cnt;
    if (cnt === 0) {
      workUsed += work;
      return false;
    }
  }
  let any = false;
  for (let ai = 0; ai < actN[n]!; ai++) {
    const s = act[n * S + ai]!;
    if (auto.accept[s]) {
      B[n * S + s] = 1;
      any = true;
    }
  }
  if (!any) {
    workUsed += work;
    return false;
  }
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i]!;
    const base = i * S;
    const next = (i + 1) * S;
    work += actN[i]!;
    for (let ai = 0; ai < actN[i]!; ai++) {
      const s = act[base + ai]!;
      if (c !== EMPTY) {
        const ns = auto.transF[s]!;
        if (ns >= 0 && B[next + ns]) {
          B[base + s] = 1;
          continue;
        }
      }
      if (c !== FILLED) {
        const ns = auto.transE[s]!;
        if (ns >= 0 && B[next + ns]) B[base + s] = 1;
      }
    }
  }
  workUsed += work;
  return true;
}

const COUNT_CAP = 1e12;

// Filled share per cell over completions (for initial phases and fallback).
// Assumes lineReach just ran on the same cells/automaton and returned true.
function lineShares(cells: Int8Array, auto: Automaton, filledShare: Float64Array): void {
  const n = cells.length;
  const S = auto.states;
  workUsed += n * S;
  const F = scratchF;
  const B = scratchB;
  const CF = scratchCF;
  const CB = scratchCB;
  CF.fill(0, 0, (n + 1) * S);
  CB.fill(0, 0, (n + 1) * S);
  CF[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = cells[i]!;
    const base = i * S;
    const next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const cnt = CF[base + s]!;
      if (cnt === 0) continue;
      if (c !== EMPTY) {
        const ns = auto.transF[s]!;
        if (ns >= 0 && B[next + ns]) CF[next + ns] = Math.min(COUNT_CAP, CF[next + ns]! + cnt);
      }
      if (c !== FILLED) {
        const ns = auto.transE[s]!;
        if (ns >= 0 && B[next + ns]) CF[next + ns] = Math.min(COUNT_CAP, CF[next + ns]! + cnt);
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) {
    if (auto.accept[s]) {
      CB[n * S + s] = B[n * S + s] ? 1 : 0;
      total = Math.min(COUNT_CAP, total + CF[n * S + s]!);
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i]!;
    const base = i * S;
    const next = (i + 1) * S;
    let filledPaths = 0;
    for (let s = 0; s < S; s++) {
      if (!F[base + s]) continue;
      let ways = 0;
      if (c !== EMPTY) {
        const ns = auto.transF[s]!;
        if (ns >= 0 && B[next + ns]) {
          ways += CB[next + ns]!;
          filledPaths += CF[base + s]! * CB[next + ns]!;
        }
      }
      if (c !== FILLED) {
        const ns = auto.transE[s]!;
        if (ns >= 0 && B[next + ns]) ways += CB[next + ns]!;
      }
      CB[base + s] = Math.min(COUNT_CAP, ways);
    }
    filledShare[i] = total > 0 ? Math.min(1, filledPaths / total) : 0;
  }
}

// Fill bitsF/bitsB with forward/backward reachable-state sets for a line.
// Returns false when the line is infeasible.
function computeFB(cells: Int8Array, auto: Automaton): boolean {
  const n = cells.length;
  if (bitsF.length < (n + 1) * 3) {
    bitsF = new Uint32Array((n + 1) * 3);
    bitsB = new Uint32Array((n + 1) * 3);
  }
  const F = bitsF;
  const B = bitsB;
  F.fill(0, 0, (n + 1) * 3);
  B.fill(0, 0, (n + 1) * 3);
  F[0] = 1;
  const fs = auto.fillSrc;
  const es = auto.emptySelf;
  const cp = auto.complete;
  for (let i = 0; i < n; i++) {
    const c = cells[i]!;
    const b = i * 3;
    const nx = (i + 1) * 3;
    const c0 = F[b]!;
    const c1 = F[b + 1]!;
    const c2 = F[b + 2]!;
    let n0 = 0;
    let n1 = 0;
    let n2 = 0;
    if (c !== EMPTY) {
      const a0 = c0 & fs[0]!;
      const a1 = c1 & fs[1]!;
      const a2 = c2 & fs[2]!;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
    }
    if (c !== FILLED) {
      n0 |= c0 & es[0]!;
      n1 |= c1 & es[1]!;
      n2 |= c2 & es[2]!;
      const a0 = c0 & cp[0]!;
      const a1 = c1 & cp[1]!;
      const a2 = c2 & cp[2]!;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
    }
    F[nx] = n0;
    F[nx + 1] = n1;
    F[nx + 2] = n2;
    if ((n0 | n1 | n2) === 0) return false;
  }
  const am = auto.acceptMask;
  B[n * 3] = F[n * 3]! & am[0]!;
  B[n * 3 + 1] = F[n * 3 + 1]! & am[1]!;
  B[n * 3 + 2] = F[n * 3 + 2]! & am[2]!;
  if ((B[n * 3]! | B[n * 3 + 1]! | B[n * 3 + 2]!) === 0) return false;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i]!;
    const b = i * 3;
    const nx = (i + 1) * 3;
    const b0 = B[nx]!;
    const b1 = B[nx + 1]!;
    const b2 = B[nx + 2]!;
    const r0 = (b0 >>> 1) | (b1 << 31);
    const r1 = (b1 >>> 1) | (b2 << 31);
    const r2 = b2 >>> 1;
    let p0 = 0;
    let p1 = 0;
    let p2 = 0;
    if (c !== EMPTY) {
      p0 |= r0 & fs[0]!;
      p1 |= r1 & fs[1]!;
      p2 |= r2 & fs[2]!;
    }
    if (c !== FILLED) {
      p0 |= (b0 & es[0]!) | (r0 & cp[0]!);
      p1 |= (b1 & es[1]!) | (r1 & cp[1]!);
      p2 |= (b2 & es[2]!) | (r2 & cp[2]!);
    }
    B[b] = F[b]! & p0;
    B[b + 1] = F[b + 1]! & p1;
    B[b + 2] = F[b + 2]! & p2;
  }
  return true;
}

// Completion count of a line (capped), via numeric DP over the F/B sets.
function lineCompletions(cells: Int8Array, auto: Automaton): number {
  const n = cells.length;
  workUsed += n * 8;
  if (!computeFB(cells, auto)) return 0;
  const F = bitsF;
  const B = bitsB;
  const S = auto.states;
  ensureScratch((n + 1) * S);
  const CF = scratchCF;
  CF.fill(0, 0, (n + 1) * S);
  CF[0] = 1;
  const inB = (pos: number, s: number): boolean => (B[pos * 3 + (s >> 5)]! & (1 << (s & 31))) !== 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i]!;
    const base = i * S;
    const next = (i + 1) * S;
    for (let wi = 0; wi < 3; wi++) {
      let word = F[i * 3 + wi]!;
      while (word !== 0) {
        const bit = word & -word;
        const s = wi * 32 + (31 - Math.clz32(bit));
        word ^= bit;
        const cnt = CF[base + s]!;
        if (cnt === 0) continue;
        if (c !== EMPTY) {
          const ns = auto.transF[s]!;
          if (ns >= 0 && inB(i + 1, ns)) CF[next + ns] = Math.min(COUNT_CAP, CF[next + ns]! + cnt);
        }
        if (c !== FILLED) {
          const ns = auto.transE[s]!;
          if (ns >= 0 && inB(i + 1, ns)) CF[next + ns] = Math.min(COUNT_CAP, CF[next + ns]! + cnt);
        }
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (auto.accept[s]) total = Math.min(COUNT_CAP, total + CF[n * S + s]!);
  return total;
}

// ---------------------------------------------------------------------------
// Line energy for the local-search phase hint: fewest flips to satisfy the
// clue (locked cells priced at INF), plus per-cell through-costs so a flip's
// energy delta is O(1).
// ---------------------------------------------------------------------------

const INF = 1e9;

interface LineEnergy {
  energy: number;
  throughF: Float64Array;
  throughE: Float64Array;
}

function lineEnergy(cells: Int8Array, locked: Uint8Array, auto: Automaton, out: LineEnergy): void {
  const n = cells.length;
  const S = auto.states;
  workUsed += n * S;
  ensureScratch((n + 1) * S);
  const CF = scratchCF;
  const CB = scratchCB;
  CF.fill(INF, 0, (n + 1) * S);
  CB.fill(INF, 0, (n + 1) * S);
  CF[0] = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const next = (i + 1) * S;
    const cf = cells[i] === FILLED ? 0 : locked[i] ? INF : 1;
    const ce = cells[i] === EMPTY ? 0 : locked[i] ? INF : 1;
    for (let s = 0; s < S; s++) {
      const cur = CF[base + s]!;
      if (cur >= INF) continue;
      const nsF = auto.transF[s]!;
      if (nsF >= 0 && cur + cf < CF[next + nsF]!) CF[next + nsF] = cur + cf;
      const nsE = auto.transE[s]!;
      if (nsE >= 0 && cur + ce < CF[next + nsE]!) CF[next + nsE] = cur + ce;
    }
  }
  let energy = INF;
  for (let s = 0; s < S; s++) {
    if (auto.accept[s]) {
      CB[n * S + s] = 0;
      if (CF[n * S + s]! < energy) energy = CF[n * S + s]!;
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const next = (i + 1) * S;
    const cf = cells[i] === FILLED ? 0 : locked[i] ? INF : 1;
    const ce = cells[i] === EMPTY ? 0 : locked[i] ? INF : 1;
    for (let s = 0; s < S; s++) {
      let best = INF;
      const nsF = auto.transF[s]!;
      if (nsF >= 0) best = Math.min(best, cf + CB[next + nsF]!);
      const nsE = auto.transE[s]!;
      if (nsE >= 0) best = Math.min(best, ce + CB[next + nsE]!);
      CB[base + s] = best;
    }
  }
  out.energy = energy;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const next = (i + 1) * S;
    const cf = cells[i] === FILLED ? 0 : locked[i] ? INF : 1;
    const ce = cells[i] === EMPTY ? 0 : locked[i] ? INF : 1;
    let throughF = INF;
    let throughE = INF;
    for (let s = 0; s < S; s++) {
      const cur = CF[base + s]!;
      if (cur >= INF) continue;
      const nsF = auto.transF[s]!;
      if (nsF >= 0) throughF = Math.min(throughF, cur + cf + CB[next + nsF]!);
      const nsE = auto.transE[s]!;
      if (nsE >= 0) throughE = Math.min(throughE, cur + ce + CB[next + nsE]!);
    }
    out.throughF[i] = throughF;
    out.throughE[i] = throughE;
  }
}

function flipDelta(value: number, throughF: number, throughE: number, energy: number): number {
  const next = value === FILLED ? Math.min(throughF + 1, throughE - 1) : Math.min(throughE + 1, throughF - 1);
  return next - energy;
}

// ---------------------------------------------------------------------------
// CDCL solver. Variables are cells; literal = var*2 + (filled ? 1 : 0),
// negation = literal ^ 1. Line ids: rows 0..h-1, columns h..h+w-1.
// ---------------------------------------------------------------------------

interface Clause {
  lits: Int32Array;
  activity: number;
  lbd: number;
  deleted: boolean;
}

class Solver {
  readonly w: number;
  readonly h: number;
  readonly nVars: number;
  private p: Puzzle;
  private rowAuto: Automaton[];
  private colAuto: Automaton[];
  private buf: Int8Array;

  private val: Int8Array;
  private levelOf: Int32Array;
  private reasonLine: Int32Array; // -1 decision, -2 clause, >=0 line id
  private reasonClause: Int32Array;
  private trail: number[] = [];
  private trailPos: Int32Array;
  private trailLim: number[] = [];
  private qhead = 0;
  private activity: Float64Array;
  private varInc = 1;
  private phase: Int8Array;
  private clauses: Clause[] = [];
  private watches: number[][]; // per literal: clause ids watching it
  private rowQueue: number[] = [];
  private colQueue: number[] = [];
  private rowInQ: Uint8Array;
  private colInQ: Uint8Array;
  private seen: Uint8Array;
  private lineHash1: Int32Array;
  private lineHash2: Int32Array;
  private heapVar: number[] = [];
  private heapAct: number[] = [];
  private reasonHash1: Int32Array;
  private reasonHash2: Int32Array;
  private reasonCache2 = new Map<number, Map<number, number[]>>();

  conflicts = 0;
  decisions = 0;
  targetPhase: Int8Array;

  private lineCache = new Map<number, Map<number, { ok: boolean; forced: Int32Array }>>();
  private lineCacheEntries = 0;
  private reasonCache2Entries = 0;
  private reasonCache: (number[] | null)[] = [];

  constructor(p: Puzzle) {
    this.p = p;
    this.w = p.width;
    this.h = p.height;
    this.nVars = p.width * p.height;
    this.rowAuto = p.rows.map(buildAutomaton);
    this.colAuto = p.cols.map(buildAutomaton);
    this.buf = new Int8Array(Math.max(p.width, p.height));
    this.val = new Int8Array(this.nVars);
    this.levelOf = new Int32Array(this.nVars);
    this.reasonLine = new Int32Array(this.nVars).fill(-1);
    this.reasonClause = new Int32Array(this.nVars).fill(-1);
    this.trailPos = new Int32Array(this.nVars).fill(-1);
    this.activity = new Float64Array(this.nVars);
    this.phase = new Int8Array(this.nVars).fill(FILLED);
    this.watches = Array.from({ length: this.nVars * 2 }, () => []);
    this.seen = new Uint8Array(this.nVars);
    this.reasonCache = new Array(this.nVars).fill(null);
    this.rowInQ = new Uint8Array(p.height);
    this.colInQ = new Uint8Array(p.width);
    this.lineHash1 = new Int32Array(p.height + p.width);
    this.lineHash2 = new Int32Array(p.height + p.width);
    this.initHashes();
    for (let v = 0; v < this.nVars; v++) this.heapPush(v);
    this.reasonHash1 = new Int32Array(this.nVars);
    this.reasonHash2 = new Int32Array(this.nVars);
    this.targetPhase = new Int8Array(this.nVars);
    this.lineMemos = new Array(p.height + p.width).fill(null);
  }

  private initHashes(): void {
    for (let lineId = 0; lineId < this.h + this.w; lineId++) {
      const len = lineId < this.h ? this.w : this.h;
      let h1 = Math.imul(lineId + 1, 2654435761) ^ 2166136261;
      let h2 = Math.imul(lineId + 1, 2246822519) ^ 4242424242;
      for (let i = 0; i < len; i++) {
        h1 ^= Solver.mix1(i, UNKNOWN);
        h2 ^= Solver.mix2(i, UNKNOWN);
      }
      this.lineHash1[lineId] = h1;
      this.lineHash2[lineId] = h2;
    }
  }

  private static mix1(i: number, val: number): number {
    let z = Math.imul(i + 1, 0x9e3779b1) ^ Math.imul(val + 3, 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) | 0;
  }

  private static mix2(i: number, val: number): number {
    let z = Math.imul(i + 7, 0x27d4eb2f) ^ Math.imul(val + 11, 0x165667b1);
    z = Math.imul(z ^ (z >>> 15), 0x9fb21c65);
    return (z ^ (z >>> 14)) | 0;
  }

  private decisionLevel(): number {
    return this.trailLim.length;
  }

  private heapPush(v: number): void {
    const hv = this.heapVar;
    const ha = this.heapAct;
    hv.push(v);
    ha.push(this.activity[v]!);
    let i = hv.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (ha[parent]! >= ha[i]!) break;
      const tv = hv[parent]!;
      hv[parent] = hv[i]!;
      hv[i] = tv;
      const ta = ha[parent]!;
      ha[parent] = ha[i]!;
      ha[i] = ta;
      i = parent;
    }
  }

  private rebuildHeap(): void {
    this.heapVar.length = 0;
    this.heapAct.length = 0;
    for (let v = 0; v < this.nVars; v++) if (this.val[v] === UNKNOWN) this.heapPush(v);
  }

  private heapPopMax(): number {
    const hv = this.heapVar;
    const ha = this.heapAct;
    while (hv.length > 0) {
      const topV = hv[0]!;
      const topA = ha[0]!;
      const lastV = hv.pop()!;
      const lastA = ha.pop()!;
      if (hv.length > 0) {
        hv[0] = lastV;
        ha[0] = lastA;
        let i = 0;
        for (;;) {
          const l = i * 2 + 1;
          const r = l + 1;
          let m = i;
          if (l < hv.length && ha[l]! > ha[m]!) m = l;
          if (r < hv.length && ha[r]! > ha[m]!) m = r;
          if (m === i) break;
          const tv = hv[m]!;
          hv[m] = hv[i]!;
          hv[i] = tv;
          const ta = ha[m]!;
          ha[m] = ha[i]!;
          ha[i] = ta;
          i = m;
        }
      }
      if (this.val[topV] === UNKNOWN && topA === this.activity[topV]) return topV;
    }
    return -1;
  }

  private litTrue(lit: number): boolean {
    const v = this.val[lit >> 1]!;
    return v !== UNKNOWN && (v === FILLED) === (lit & 1 ? true : false);
  }

  private litFalse(lit: number): boolean {
    const v = this.val[lit >> 1]!;
    return v !== UNKNOWN && (v === FILLED) !== (lit & 1 ? true : false);
  }

  private assign(v: number, value: number, reasonLine: number, reasonClause: number): void {
    if (this.val[v] !== UNKNOWN) return;
    this.val[v] = value;
    this.levelOf[v] = this.decisionLevel();
    this.reasonLine[v] = reasonLine;
    this.reasonClause[v] = reasonClause;
    this.trailPos[v] = this.trail.length;
    this.trail.push(v);
    const y = Math.floor(v / this.w);
    const x = v % this.w;
    this.lineHash1[y] = this.lineHash1[y]! ^ Solver.mix1(x, UNKNOWN) ^ Solver.mix1(x, value);
    this.lineHash2[y] = this.lineHash2[y]! ^ Solver.mix2(x, UNKNOWN) ^ Solver.mix2(x, value);
    const colId = this.h + x;
    this.lineHash1[colId] = this.lineHash1[colId]! ^ Solver.mix1(y, UNKNOWN) ^ Solver.mix1(y, value);
    this.lineHash2[colId] = this.lineHash2[colId]! ^ Solver.mix2(y, UNKNOWN) ^ Solver.mix2(y, value);
    if (!this.rowInQ[y]) {
      this.rowInQ[y] = 1;
      this.rowQueue.push(y);
    }
    if (!this.colInQ[x]) {
      this.colInQ[x] = 1;
      this.colQueue.push(x);
    }
    if (reasonLine >= 0) {
      this.reasonHash1[v] = this.lineHash1[reasonLine]!;
      this.reasonHash2[v] = this.lineHash2[reasonLine]!;
    }
  }

  private unassignTo(level: number): void {
    const target = level === 0 ? 0 : this.trailLim[level - 1]!;
    // trailLim[k] is the trail index where level k+1 starts; keep levels <= level.
    const keep = level >= this.trailLim.length ? this.trail.length : this.trailLim[level]!;
    void target;
    for (let i = this.trail.length - 1; i >= keep; i--) {
      const v = this.trail[i]!;
      const oldVal = this.val[v]!;
      this.phase[v] = oldVal;
      this.val[v] = UNKNOWN;
      this.trailPos[v] = -1;
      this.reasonLine[v] = -1;
      this.reasonClause[v] = -1;
      this.reasonCache[v] = null;
      const y = Math.floor(v / this.w);
      const x = v % this.w;
      this.lineHash1[y] = this.lineHash1[y]! ^ Solver.mix1(x, UNKNOWN) ^ Solver.mix1(x, oldVal);
      this.lineHash2[y] = this.lineHash2[y]! ^ Solver.mix2(x, UNKNOWN) ^ Solver.mix2(x, oldVal);
      const colId = this.h + x;
      this.lineHash1[colId] = this.lineHash1[colId]! ^ Solver.mix1(y, UNKNOWN) ^ Solver.mix1(y, oldVal);
      this.lineHash2[colId] = this.lineHash2[colId]! ^ Solver.mix2(y, UNKNOWN) ^ Solver.mix2(y, oldVal);
      this.heapPush(v);
    }
    this.trail.length = keep;
    this.trailLim.length = level;
    if (this.qhead > keep) this.qhead = keep;
    this.rowQueue.length = 0;
    this.colQueue.length = 0;
    this.rowInQ.fill(0);
    this.colInQ.fill(0);
  }

  // Boolean constraint propagation over learned clauses. Returns a conflict
  // clause id, or -1.
  private bcp(): number {
    while (this.qhead < this.trail.length) {
      const v = this.trail[this.qhead++]!;
      workUsed += 1;
      const falseLit = v * 2 + (this.val[v] === FILLED ? 0 : 1);
      const watchList = this.watches[falseLit]!;
      let i = 0;
      while (i < watchList.length) {
        const cid = watchList[i]!;
        const clause = this.clauses[cid]!;
        if (clause.deleted) {
          watchList[i] = watchList[watchList.length - 1]!;
          watchList.pop();
          continue;
        }
        const lits = clause.lits;
        // Make lits[1] the falsified watched literal.
        if (lits[0] === falseLit) {
          lits[0] = lits[1]!;
          lits[1] = falseLit;
        }
        if (this.litTrue(lits[0]!)) {
          i++;
          continue;
        }
        let moved = false;
        for (let j = 2; j < lits.length; j++) {
          if (!this.litFalse(lits[j]!)) {
            const tmp = lits[1]!;
            lits[1] = lits[j]!;
            lits[j] = tmp;
            this.watches[lits[1]!]!.push(cid);
            watchList[i] = watchList[watchList.length - 1]!;
            watchList.pop();
            moved = true;
            break;
          }
        }
        if (moved) continue;
        if (this.litFalse(lits[0]!)) return cid;
        // Unit: assign lits[0].
        const uv = lits[0]! >> 1;
        this.assign(uv, lits[0]! & 1 ? FILLED : EMPTY, -2, cid);
        i++;
      }
    }
    return -1;
  }

  private readRow(y: number): Int8Array {
    const buf = this.buf.subarray(0, this.w);
    for (let x = 0; x < this.w; x++) buf[x] = this.val[y * this.w + x]!;
    return buf;
  }

  private readCol(x: number): Int8Array {
    const buf = this.buf.subarray(0, this.h);
    for (let y = 0; y < this.h; y++) buf[y] = this.val[y * this.w + x]!;
    return buf;
  }

  // Solve one line (cached by its exact cell pattern): feasibility plus the
  // cells every completion agrees on, as flat [pos, value, ...] pairs.
  private lineMemos: ({ cells: Int8Array; F: Uint32Array; B: Uint32Array; ok: boolean; forced: Int32Array; failAt: number } | null)[] = [];

  // Incremental line solve reusing the line's last F/B sets: forward sets
  // before the first changed cell and backward sets after the last
  // unchanged suffix stay valid.
  private solveLineMemo(lineId: number, cells: Int8Array, auto: Automaton): { ok: boolean; forced: Int32Array } {
    const n = cells.length;
    const memo = this.lineMemos[lineId];
    if (!memo || memo.cells.length !== n) {
      const result = solveLineBits(cells, auto);
      let failAt = n + 1;
      for (let i = 0; i <= n; i++) {
        if ((bitsF[i * 3]! | bitsF[i * 3 + 1]! | bitsF[i * 3 + 2]!) === 0) {
          failAt = i;
          break;
        }
      }
      this.lineMemos[lineId] = {
        cells: Int8Array.from(cells),
        F: Uint32Array.from(bitsF.subarray(0, (n + 1) * 3)),
        B: Uint32Array.from(bitsB.subarray(0, (n + 1) * 3)),
        ok: result.ok,
        forced: result.forced,
        failAt,
      };
      return result;
    }
    let firstDiff = -1;
    let lastDiff = -1;
    for (let i = 0; i < n; i++) {
      if (cells[i] !== memo.cells[i]) {
        if (firstDiff < 0) firstDiff = i;
        lastDiff = i;
      }
    }
    if (firstDiff < 0) return { ok: memo.ok, forced: memo.forced };
    if (bitsF.length < (n + 1) * 3) {
      bitsF = new Uint32Array((n + 1) * 3);
      bitsB = new Uint32Array((n + 1) * 3);
    }
    const F = bitsF;
    const B = bitsB;
    F.set(memo.F);
    B.set(memo.B);
    const fs = auto.fillSrc;
    const es = auto.emptySelf;
    const cp = auto.complete;
    const start = Math.min(firstDiff, memo.failAt);
    workUsed += (n - start) * 2 + n;
    let feasible = true;
    let newFailAt = n + 1;
    for (let i = start; i < n; i++) {
      const c = cells[i]!;
      const b = i * 3;
      const nx = (i + 1) * 3;
      const c0 = F[b]!;
      const c1 = F[b + 1]!;
      const c2 = F[b + 2]!;
      let n0 = 0;
      let n1 = 0;
      let n2 = 0;
      if (c !== EMPTY) {
        const a0 = c0 & fs[0]!;
        const a1 = c1 & fs[1]!;
        const a2 = c2 & fs[2]!;
        n0 |= a0 << 1;
        n1 |= (a1 << 1) | (a0 >>> 31);
        n2 |= (a2 << 1) | (a1 >>> 31);
      }
      if (c !== FILLED) {
        n0 |= c0 & es[0]!;
        n1 |= c1 & es[1]!;
        n2 |= c2 & es[2]!;
        const a0 = c0 & cp[0]!;
        const a1 = c1 & cp[1]!;
        const a2 = c2 & cp[2]!;
        n0 |= a0 << 1;
        n1 |= (a1 << 1) | (a0 >>> 31);
        n2 |= (a2 << 1) | (a1 >>> 31);
      }
      F[nx] = n0;
      F[nx + 1] = n1;
      F[nx + 2] = n2;
      if ((n0 | n1 | n2) === 0) {
        feasible = false;
        newFailAt = i + 1;
        break;
      }
    }
    const am = auto.acceptMask;
    if (feasible) {
      B[n * 3] = F[n * 3]! & am[0]!;
      B[n * 3 + 1] = F[n * 3 + 1]! & am[1]!;
      B[n * 3 + 2] = F[n * 3 + 2]! & am[2]!;
      if ((B[n * 3]! | B[n * 3 + 1]! | B[n * 3 + 2]!) === 0) feasible = false;
    }
    if (!feasible) {
      memo.cells.set(cells);
      memo.F.set(F.subarray(0, (n + 1) * 3));
      memo.ok = false;
      memo.failAt = newFailAt;
      memo.forced = new Int32Array(0);
      return { ok: false, forced: memo.forced };
    }
    memo.failAt = n + 1;
    for (let i = n - 1; i >= 0; i--) {
      const c = cells[i]!;
      const b = i * 3;
      const nx = (i + 1) * 3;
      const b0 = B[nx]!;
      const b1 = B[nx + 1]!;
      const b2 = B[nx + 2]!;
      const r0 = (b0 >>> 1) | (b1 << 31);
      const r1 = (b1 >>> 1) | (b2 << 31);
      const r2 = b2 >>> 1;
      let p0 = 0;
      let p1 = 0;
      let p2 = 0;
      if (c !== EMPTY) {
        p0 |= r0 & fs[0]!;
        p1 |= r1 & fs[1]!;
        p2 |= r2 & fs[2]!;
      }
      if (c !== FILLED) {
        p0 |= (b0 & es[0]!) | (r0 & cp[0]!);
        p1 |= (b1 & es[1]!) | (r1 & cp[1]!);
        p2 |= (b2 & es[2]!) | (r2 & cp[2]!);
      }
      const nb0 = F[b]! & p0;
      const nb1 = F[b + 1]! & p1;
      const nb2 = F[b + 2]! & p2;
      const unchanged = nb0 === B[b]! && nb1 === B[b + 1]! && nb2 === B[b + 2]!;
      B[b] = nb0;
      B[b + 1] = nb1;
      B[b + 2] = nb2;
      workUsed += 2;
      if (unchanged && i < firstDiff && memo.ok) break;
    }
    const forced: number[] = [];
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const b = i * 3;
      const nx = (i + 1) * 3;
      const c0 = F[b]!;
      const c1 = F[b + 1]!;
      const c2 = F[b + 2]!;
      const b0 = B[nx]!;
      const b1 = B[nx + 1]!;
      const b2 = B[nx + 2]!;
      const a0 = c0 & fs[0]!;
      const a1 = c1 & fs[1]!;
      const a2 = c2 & fs[2]!;
      const canF = ((a0 << 1) & b0) | (((a1 << 1) | (a0 >>> 31)) & b1) | (((a2 << 1) | (a1 >>> 31)) & b2);
      const d0 = c0 & cp[0]!;
      const d1 = c1 & cp[1]!;
      const d2 = c2 & cp[2]!;
      const canE = ((c0 & es[0]!) & b0) | ((c1 & es[1]!) & b1) | ((c2 & es[2]!) & b2) | ((d0 << 1) & b0) | (((d1 << 1) | (d0 >>> 31)) & b1) | (((d2 << 1) | (d1 >>> 31)) & b2);
      if (canF === 0 && canE === 0) {
        memo.cells.set(cells);
        memo.F.set(F.subarray(0, (n + 1) * 3));
        memo.B.set(B.subarray(0, (n + 1) * 3));
        memo.ok = false;
        memo.forced = new Int32Array(0);
        return { ok: false, forced: memo.forced };
      }
      if (canF !== 0 && canE === 0) forced.push(i, FILLED);
      else if (canE !== 0 && canF === 0) forced.push(i, EMPTY);
    }
    memo.cells.set(cells);
    memo.F.set(F.subarray(0, (n + 1) * 3));
    memo.B.set(B.subarray(0, (n + 1) * 3));
    memo.ok = true;
    memo.forced = Int32Array.from(forced);
    return { ok: true, forced: memo.forced };
  }

  private solveLineCached(lineId: number, cells: Int8Array, auto: Automaton, useLineHash = false): { ok: boolean; forced: Int32Array } {
    // Two independent 64-bit-combined hashes key the cache; a collision
    // across the whole run is negligible and the key is input-determined.
    let h1: number;
    let h2: number;
    if (useLineHash) {
      h1 = this.lineHash1[lineId]!;
      h2 = this.lineHash2[lineId]!;
    } else {
      h1 = Math.imul(lineId + 1, 2654435761) ^ 2166136261;
      h2 = Math.imul(lineId + 1, 2246822519) ^ 4242424242;
      for (let i = 0; i < cells.length; i++) {
        h1 ^= Solver.mix1(i, cells[i]!);
        h2 ^= Solver.mix2(i, cells[i]!);
      }
      workUsed += cells.length;
    }
    const inner = this.lineCache.get(h1);
    if (inner) {
      const hit = inner.get(h2);
      if (hit) {
        return hit;
      }
    }
    const result = this.solveLineMemo(lineId, cells, auto);
    if (this.lineCacheEntries > 250_000) {
      this.lineCache.clear();
      this.lineCacheEntries = 0;
    }
    const inner2 = this.lineCache.get(h1);
    if (inner2) inner2.set(h2, result);
    else this.lineCache.set(h1, new Map([[h2, result]]));
    this.lineCacheEntries++;
    return result;
  }

  // Line propagation over dirty lines. Returns a conflict line id, or -1.
  private linePropagate(): number {
    while (this.rowQueue.length > 0 || this.colQueue.length > 0) {
      while (this.rowQueue.length > 0) {
        const y = this.rowQueue.pop()!;
        this.rowInQ[y] = 0;
        const res = this.solveLineCached(y, this.readRow(y), this.rowAuto[y]!, true);
        if (!res.ok) return y;
        for (let j = 0; j < res.forced.length; j += 2) {
          const v = y * this.w + res.forced[j]!;
          if (this.val[v] === UNKNOWN) this.assign(v, res.forced[j + 1]!, y, -1);
        }
      }
      while (this.colQueue.length > 0) {
        const x = this.colQueue.pop()!;
        this.colInQ[x] = 0;
        const res = this.solveLineCached(this.h + x, this.readCol(x), this.colAuto[x]!, true);
        if (!res.ok) return this.h + x;
        for (let j = 0; j < res.forced.length; j += 2) {
          const v = res.forced[j]! * this.w + x;
          if (this.val[v] === UNKNOWN) this.assign(v, res.forced[j + 1]!, this.h + x, -1);
        }
      }
    }
    return -1;
  }

  // Full propagation: BCP and line propagation to a joint fixed point.
  // Returns { clause } or { line } conflict, or null.
  private propagate(): { clause: number } | { line: number } | null {
    for (;;) {
      const cid = this.bcp();
      if (cid >= 0) return { clause: cid };
      const line = this.linePropagate();
      if (line >= 0) return { line };
      if (this.qhead >= this.trail.length && this.rowQueue.length === 0 && this.colQueue.length === 0) return null;
    }
  }

  // Assigned vars of a line, in trail order.
  private lineAssignedVars(lineId: number): number[] {
    const out: number[] = [];
    if (lineId < this.h) {
      for (let x = 0; x < this.w; x++) {
        const v = lineId * this.w + x;
        if (this.val[v] !== UNKNOWN) out.push(v);
      }
    } else {
      const x = lineId - this.h;
      for (let y = 0; y < this.h; y++) {
        const v = y * this.w + x;
        if (this.val[v] !== UNKNOWN) out.push(v);
      }
    }
    return out;
  }

  // QuickXplain minimal-subset shrink: smallest subset of candVars that
  // keeps `infeasible(subset)` true. Trial-budgeted; on exhaustion returns
  // a conservative superset (still a valid reason/conflict set).
  private qxShrink(candVars: number[], infeasible: (subset: number[]) => boolean, trialCap: number): number[] {
    let trials = 0;
    const qx = (B: number[], C: number[]): number[] => {
      if (C.length > 0) {
        trials++;
        if (trials > trialCap) return C;
        if (infeasible(B)) return [];
      }
      if (C.length === 1) return C;
      const mid = C.length >> 1;
      const C1 = C.slice(0, mid);
      const C2 = C.slice(mid);
      const d1 = qx([...B, ...C2], C1);
      const d2 = qx([...B, ...d1], C2);
      return [...d1, ...d2];
    };
    if (candVars.length === 0) return [];
    return qx([], candVars);
  }

  // Conflict clause for an infeasible line, shrunk to a minimal subset: a
  // literal per assigned cell, forbidding exactly that combination.
  private lineConflictClause(lineId: number): number[] {
    const vars = this.lineAssignedVars(lineId);
    const isRow = lineId < this.h;
    const auto = isRow ? this.rowAuto[lineId]! : this.colAuto[lineId - this.h]!;
    const len = isRow ? this.w : this.h;
    const cells = new Int8Array(len);
    const posOf = (v: number): number => (isRow ? v % this.w : Math.floor(v / this.w));
    let keep: number[];
    if (vars.length > 4) {
      const infeasible = (subset: number[]): boolean => {
        cells.fill(UNKNOWN);
        for (const v of subset) cells[posOf(v)] = this.val[v]!;
        return !this.solveLineCached(lineId, cells, auto).ok;
      };
      const keepSet = new Set(vars);
      const ordered = [...vars].sort((a, b) => this.trailPos[b]! - this.trailPos[a]!);
      let trials = 0;
      for (const u of ordered) {
        if (trials >= 32 || keepSet.size <= 2) break;
        trials++;
        const trial = [...keepSet].filter((a) => a !== u);
        if (infeasible(trial)) keepSet.delete(u);
      }
      keep = [...keepSet];
    } else {
      const keepSet = new Set(vars);
      if (vars.length > 6) {
        const ordered = [...vars].sort((a, b) => this.trailPos[b]! - this.trailPos[a]!);
        let trials = 0;
        for (const v of ordered) {
          if (trials >= 24 || keepSet.size <= 4) break;
          trials++;
          cells.fill(UNKNOWN);
          for (const u of keepSet) if (u !== v) cells[posOf(u)] = this.val[u]!;
          if (!this.solveLineCached(lineId, cells, auto).ok) keepSet.delete(v);
        }
      }
      keep = [...keepSet];
    }
    return keep.map((v) => v * 2 + (this.val[v] === FILLED ? 0 : 1));
  }

  // Reason clause for an implied var, implied literal first. Line reasons
  // are greedily shrunk: an antecedent stays only if removing it would let
  // the line take the opposite value at v.
  private reasonClauseOf(v: number): number[] {
    if (this.reasonLine[v] === -2) {
      return [...this.clauses[this.reasonClause[v]!]!.lits];
    }
    const cached = this.reasonCache[v];
    if (cached) return cached;
    const lineId = this.reasonLine[v]!;
    const antecedents = this.lineAssignedVars(lineId).filter((u) => u !== v && this.trailPos[u]! < this.trailPos[v]!);
    // Cross-assignment reason cache keyed by the line pattern at assign time.
    const rk1 = this.reasonHash1[v]! ^ Math.imul(v + 1, 2654435761);
    const rk2 = this.reasonHash2[v]! ^ Math.imul(lineId + 1, 2246822519);
    const cached2 = this.reasonCache2.get(rk1)?.get(rk2);
    if (cached2) {
      this.reasonCache[v] = cached2;
      return cached2;
    }
    let keep = antecedents;
    if (antecedents.length > 2) {
      const isRow = lineId < this.h;
      const auto = isRow ? this.rowAuto[lineId]! : this.colAuto[lineId - this.h]!;
      const len = isRow ? this.w : this.h;
      const cells = new Int8Array(len);
      const posOf = (u: number): number => (isRow ? u % this.w : Math.floor(u / this.w));
      const opp = this.val[v] === FILLED ? EMPTY : FILLED;
      const infeasible = (subset: number[]): boolean => {
        cells.fill(UNKNOWN);
        for (const u of subset) cells[posOf(u)] = this.val[u]!;
        cells[posOf(v)] = opp;
        return !this.solveLineCached(lineId, cells, auto).ok;
      };
      const keepSet = new Set(antecedents);
      const ordered = [...antecedents].sort((a, b) => this.trailPos[b]! - this.trailPos[a]!);
      let trials = 0;
      for (const u of ordered) {
        if (trials >= 32 || keepSet.size <= 1) break;
        trials++;
        const trial = [...keepSet].filter((a) => a !== u);
        if (infeasible(trial)) keepSet.delete(u);
      }
      keep = [...keepSet];
    }
    const lits = [v * 2 + (this.val[v] === FILLED ? 1 : 0)];
    for (const u of keep) lits.push(u * 2 + (this.val[u] === FILLED ? 0 : 1));
    this.reasonCache[v] = lits;
    if (this.reasonCache2Entries > 200_000) {
      this.reasonCache2.clear();
      this.reasonCache2Entries = 0;
    }
    const inner = this.reasonCache2.get(rk1);
    if (inner) inner.set(rk2, lits);
    else this.reasonCache2.set(rk1, new Map([[rk2, lits]]));
    this.reasonCache2Entries++;
    return lits;
  }

  private bumpVar(v: number): void {
    this.activity[v] = this.activity[v]! + this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] = this.activity[i]! * 1e-100;
      this.varInc *= 1e-100;
      this.heapVar.length = 0;
      this.heapAct.length = 0;
      for (let i = 0; i < this.nVars; i++) if (this.val[i] === UNKNOWN) this.heapPush(i);
    } else if (this.val[v] === UNKNOWN) {
      this.heapPush(v);
    }
  }

  // 1-UIP conflict analysis. Returns the learned clause (asserting lit first)
  // and the backjump level.
  private analyze(conflictLits: number[]): { learnt: number[]; backLevel: number } {
    const learnt: number[] = [0];
    const seen = this.seen;
    const touched: number[] = [];
    let pathC = 0;
    let idx = this.trail.length - 1;
    let clause = conflictLits;
    let first = true;
    let uipVar = -1;
    do {
      for (let j = first ? 0 : 1; j < clause.length; j++) {
        const lit = clause[j]!;
        const v = lit >> 1;
        if (!seen[v] && this.levelOf[v]! > 0) {
          this.bumpVar(v);
          seen[v] = 1;
          touched.push(v);
          if (this.levelOf[v]! >= this.decisionLevel()) pathC++;
          else learnt.push(lit);
        }
      }
      first = false;
      while (idx >= 0 && !seen[this.trail[idx]!]) idx--;
      uipVar = this.trail[idx--]!;
      seen[uipVar] = 0;
      pathC--;
      if (pathC > 0) clause = this.reasonClauseOf(uipVar);
    } while (pathC > 0);
    learnt[0] = uipVar * 2 + (this.val[uipVar] === FILLED ? 0 : 1);
    const minimized = this.minimize(learnt);
    if (minimized !== learnt) {
      learnt.length = 0;
      learnt.push(...minimized);
    }
    for (const v of touched) seen[v] = 0;
    let backLevel = 0;
    for (let j = 1; j < learnt.length; j++) {
      backLevel = Math.max(backLevel, this.levelOf[learnt[j]! >> 1]!);
    }
    this.varInc *= 1 / 0.95;
    return { learnt, backLevel };
  }

  // Sörensson–Biere recursive minimization: drop learnt literals whose every
  // reason path leads back into the learnt clause (or level 0). Runs while
  // `seen` still marks the learnt clause's variables.
  private minimize(learnt: number[]): number[] {
    if (learnt.length <= 2) return learnt;
    let abstractLevels = 0;
    for (let j = 1; j < learnt.length; j++) abstractLevels |= 1 << (this.levelOf[learnt[j]! >> 1]! & 31);
    const toc: number[] = [];
    const out = [learnt[0]!];
    for (let j = 1; j < learnt.length; j++) {
      if (!this.litRedundant(learnt[j]! >> 1, abstractLevels, toc)) out.push(learnt[j]!);
    }
    for (const v of toc) this.seen[v] = 0;
    return out;
  }

  private litRedundant(v: number, abstractLevels: number, toc: number[]): boolean {
    const stack = [v];
    const top = toc.length;
    while (stack.length > 0) {
      const u = stack.pop()!;
      if (this.reasonLine[u] === -1) {
        for (let i = top; i < toc.length; i++) this.seen[toc[i]!] = 0;
        toc.length = top;
        return false;
      }
      const reason = this.reasonClauseOf(u);
      for (let j = 1; j < reason.length; j++) {
        const w = reason[j]! >> 1;
        if (!this.seen[w] && this.levelOf[w]! > 0) {
          if (this.reasonLine[w] !== -1 && (abstractLevels & (1 << (this.levelOf[w]! & 31))) !== 0) {
            this.seen[w] = 1;
            toc.push(w);
            stack.push(w);
          } else {
            for (let i = top; i < toc.length; i++) this.seen[toc[i]!] = 0;
            toc.length = top;
            return false;
          }
        }
      }
    }
    return true;
  }

  private addClause(lits: number[]): number {
    const cid = this.clauses.length;
    const levels = new Set<number>();
    for (const lit of lits) levels.add(this.levelOf[lit >> 1]!);
    this.clauses.push({ lits: Int32Array.from(lits), activity: 0, lbd: levels.size, deleted: false });
    if (lits.length >= 2) {
      this.watches[lits[0]!]!.push(cid);
      this.watches[lits[1]!]!.push(cid);
    }
    return cid;
  }

  private reduceClauses(): void {
    const cap = 12000;
    const keepLbd = 2;
    const learnt = this.clauses.filter((c) => !c.deleted);
    if (learnt.length <= cap) return;
    learnt.sort((a, b) => b.lbd - a.lbd || a.activity - b.activity);
    const removeCount = Math.floor(learnt.length / 2);
    for (let i = 0; i < removeCount; i++) {
      if (learnt[i]!.lbd > keepLbd && learnt[i]!.lits.length > 2) learnt[i]!.deleted = true;
    }
    for (const c of this.clauses) c.activity *= 0.5;
  }

  private pickBranchVar(): number {
    return this.heapPopMax();
  }

  // Vivify one learnt clause: assume its literals' negations in order with
  // propagation; literals implied by earlier assumptions are dropped, and a
  // conflict shortens the clause. Replaces the clause with the stronger one.
  private vivifyClause(cid: number): void {
    const clause = this.clauses[cid]!;
    const lits = [...clause.lits];
    if (lits.length < 3 || lits.length > 48) return;
    const l0 = lits[0]!;
    if (this.litTrue(l0)) {
      clause.deleted = true;
      return;
    }
    workUsed += 1500;
    this.trailLim.push(this.trail.length);
    const kept: number[] = [l0];
    let shortened = false;
    for (let i = 1; i < lits.length; i++) {
      const li = lits[i]!;
      if (this.litTrue(li)) {
        if (this.levelOf[li >> 1] === 0) {
          this.unassignTo(0);
          clause.deleted = true;
          return;
        }
        shortened = true;
        continue;
      }
      if (this.litFalse(li)) {
        shortened = true;
        continue;
      }
      this.assign(li >> 1, li & 1 ? EMPTY : FILLED, -1, -1);
      const conflict = this.propagate();
      kept.push(li);
      if (conflict) {
        shortened = true;
        break;
      }
    }
    this.unassignTo(0);
    if (!shortened || kept.length >= lits.length) return;
    clause.deleted = true;
    if (kept.length === 1) {
      this.assign(kept[0]! >> 1, kept[0]! & 1 ? FILLED : EMPTY, -2, this.addClause(kept));
    } else {
      this.addClause(kept);
    }
  }

  private vivifyBatch(): void {
    let done = 0;
    for (let cid = this.clauses.length - 1; cid >= 0 && done < 40; cid--) {
      const c = this.clauses[cid]!;
      if (c.deleted || c.lbd > 12 || c.lits.length < 3 || c.lits.length > 48) continue;
      this.vivifyClause(cid);
      done++;
      if (this.propagate()) return;
    }
  }

  private topCandidates(k: number): number[] {
    const top: number[] = [];
    for (let v = 0; v < this.nVars; v++) {
      if (this.val[v] !== UNKNOWN) continue;
      let i = top.length;
      while (i > 0 && this.activity[top[i - 1]!]! < this.activity[v]!) i--;
      if (i < k) {
        top.splice(i, 0, v);
        if (top.length > k) top.pop();
      }
    }
    return top;
  }

  // Restart-time inprocessing: probe unknown cells of low-completion
  // lines at level 0; a conflicting probe is learned from immediately,
  // which asserts the opposite value at level 0.
  private probeInprocess(budget: number): void {
    let probes = 0;
    for (let round = 0; round < 2; round++) {
      const candidates: number[] = [];
      for (let y = 0; y < this.h; y++) {
        if (lineCompletions(this.readRow(y), this.rowAuto[y]!) > 256) continue;
        for (let x = 0; x < this.w; x++) {
          const v = y * this.w + x;
          if (this.val[v] === UNKNOWN) candidates.push(v);
        }
      }
      for (let x = 0; x < this.w; x++) {
        if (lineCompletions(this.readCol(x), this.colAuto[x]!) > 256) continue;
        for (let y = 0; y < this.h; y++) {
          const v = y * this.w + x;
          if (this.val[v] === UNKNOWN && !candidates.includes(v)) candidates.push(v);
        }
      }
      if (candidates.length === 0) return;
      let learned = false;
      for (const v of candidates) {
        if (this.val[v] !== UNKNOWN) continue;
        if (probes >= 800 || workUsed > budget) return;
        probes++;
        for (const value of [FILLED, EMPTY]) {
          this.trailLim.push(this.trail.length);
          this.assign(v, value, -1, -1);
          const conflict = this.propagate();
          if (conflict) {
            this.handleConflict(conflict);
            learned = true;
            break;
          }
          this.unassignTo(0);
        }
        if (learned) break;
      }
      if (!learned) return;
    }
  }

  // Handle a propagation conflict: analyze, learn, backjump, assert.
  private handleConflict(conflict: { clause: number } | { line: number }): void {
    this.conflicts++;
    workUsed += 300;
    if (DEBUG && this.conflicts % 2000 === 0) console.error(`  conflicts=${this.conflicts} decisions=${this.decisions} level0=${this.trailLim.length > 0 ? this.trailLim[0] : this.trail.length} work=${workUsed}`);
    const conflictLits = 'clause' in conflict ? [...this.clauses[conflict.clause]!.lits] : this.lineConflictClause(conflict.line);
    if ('clause' in conflict) this.clauses[conflict.clause]!.activity += 1;
    const { learnt, backLevel } = this.analyze(conflictLits);
    if (learnt.length === 0 || learnt.some((l) => !Number.isFinite(l))) {
      throw new Error('bad learnt');
    }
    this.unassignTo(backLevel);
    const cid = this.addClause(learnt);
    const av = learnt[0]! >> 1;
    this.assign(av, learnt[0]! & 1 ? FILLED : EMPTY, -2, cid);
  }

  // Lookahead decision: probe the most active variables on both values.
  // A probe that conflicts is learned from immediately (failed literal);
  // otherwise the variable whose probes imply the most wins, on its
  // more-implying value. Returns 'learned', a decision, or null on budget.
  private lookahead(budget: number): 'learned' | { v: number; value: number } | null {
    const level = this.decisionLevel();
    const K = 8;
    const laDepth = 20;
    if (K <= 0 || level > laDepth) {
      const v = this.pickBranchVar();
      if (v < 0) return null;
      const value = this.targetPhase[v] !== UNKNOWN ? this.targetPhase[v]! : this.phase[v]!;
      return { v, value };
    }
    const cands = this.topCandidates(K);
    if (cands.length === 0) return null;
    let bestScore = -1;
    let bestVar = cands[0]!;
    let bestValue = this.phase[bestVar]!;
    for (const v of cands) {
      let scoreF = 0;
      let scoreE = 0;
      for (const value of [FILLED, EMPTY]) {
        if (workUsed > budget) return null;
        const startLen = this.trail.length;
        this.trailLim.push(startLen);
        this.assign(v, value, -1, -1);
        const conflict = this.propagate();
        if (conflict) {
          if (this.decisionLevel() === 0) return null;
          this.handleConflict(conflict);
          return 'learned';
        }
        const implied = this.trail.length - startLen;
        if (value === FILLED) scoreF = implied;
        else scoreE = implied;
        this.unassignTo(level);
      }
      const score = (scoreF + 1) * (scoreE + 1);
      if (score > bestScore) {
        bestScore = score;
        bestVar = v;
        bestValue = scoreF >= scoreE ? FILLED : EMPTY;
      }
    }
    return { v: bestVar, value: bestValue };
  }

  private luby(i: number): number {
    // Standard Luby sequence.
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }

  // Initial phases and activities from line shares/completions on the empty
  // grid: cells in lines with fewer completions start more active.
  private initPhases(): void {
    const rowShare: Float64Array[] = [];
    const rowWeight = new Float64Array(this.h);
    for (let y = 0; y < this.h; y++) {
      const cells = this.readRow(y);
      const s = new Float64Array(this.w).fill(0.5);
      if (lineReach(cells, this.rowAuto[y]!)) {
        lineShares(cells, this.rowAuto[y]!, s);
        rowWeight[y] = 1 / (1 + Math.log10(1 + this.lastCompletions(cells, this.rowAuto[y]!)));
      }
      rowShare.push(s);
    }
    for (let x = 0; x < this.w; x++) {
      const cells = this.readCol(x);
      const s = new Float64Array(this.h).fill(0.5);
      let colWeight = 0;
      if (lineReach(cells, this.colAuto[x]!)) {
        lineShares(cells, this.colAuto[x]!, s);
        colWeight = 1 / (1 + Math.log10(1 + this.lastCompletions(cells, this.colAuto[x]!)));
      }
      for (let y = 0; y < this.h; y++) {
        const v = y * this.w + x;
        this.phase[v] = rowShare[y]![x]! + s[y]! >= 1 ? FILLED : EMPTY;
        this.activity[v] = rowWeight[y]! + colWeight;
      }
    }
    this.rebuildHeap();
  }

  // Completion count from the counting DP tables lineShares just filled:
  // recompute cheaply from scratchCF accept states.
  private lastCompletions(cells: Int8Array, auto: Automaton): number {
    const n = cells.length;
    const S = auto.states;
    let total = 0;
    for (let s = 0; s < S; s++) {
      if (auto.accept[s]) total = Math.min(COUNT_CAP, total + scratchCF[n * S + s]!);
    }
    return total;
  }

  // Focused local search (min-conflicts over line energies) producing a hint
  // grid: its values become decision phases, its violated lines boost
  // activities. Returns the best grid found and its energy.
  // Line-repair local search: each move re-solves one conflicted line to the
  // completion minimizing the perpendicular energy increase (exact via
  // per-cell flip deltas), with sideways/noise moves and seeded restarts.
  // Deterministic: the RNG seed derives from the puzzle content.
  localSearch2(budget: number): { grid: Int8Array; energy: number } {
    const { w, h } = this;
    let seed = (w * 2654435761) ^ (h * 2246822519);
    for (let y = 0; y < h; y++) seed = Math.imul(seed ^ this.rowAuto[y]!.states, 3266489917);
    for (let x = 0; x < w; x++) seed = Math.imul(seed ^ this.colAuto[x]!.states, 668265263);
    let rngState = seed >>> 0 || 1;
    const rng = (): number => {
      rngState = (rngState + 0x6d2b79f5) >>> 0;
      let t = rngState;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const grid = new Int8Array(this.nVars);
    // Locked cells: root-propagated assignments stay fixed.
    const locked = new Uint8Array(this.nVars);
    for (let i = 0; i < this.trail.length; i++) locked[this.trail[i]!] = 1;
    for (let v = 0; v < this.nVars; v++) {
      grid[v] = locked[v] ? this.val[v]! : this.phase[v]!;
    }
    const rowE = new Float64Array(h);
    const colE = new Float64Array(w);
    const rowFlip: Float64Array[] = [];
    const colFlip: Float64Array[] = [];
    for (let y = 0; y < h; y++) rowFlip.push(new Float64Array(w));
    for (let x = 0; x < w; x++) colFlip.push(new Float64Array(h));
    const rowCells = new Int8Array(w);
    const colCells = new Int8Array(h);
    const rowLock = new Uint8Array(w);
    const colLock = new Uint8Array(h);
    const out: LineEnergy = { energy: 0, throughF: new Float64Array(Math.max(w, h)), throughE: new Float64Array(Math.max(w, h)) };
    const recomputeRow = (y: number): void => {
      for (let x = 0; x < w; x++) {
        rowCells[x] = grid[y * w + x]!;
        rowLock[x] = locked[y * w + x]!;
      }
      lineEnergy(rowCells, rowLock, this.rowAuto[y]!, out);
      rowE[y] = out.energy;
      for (let x = 0; x < w; x++) rowFlip[y]![x] = flipDelta(grid[y * w + x]!, out.throughF[x]!, out.throughE[x]!, out.energy);
    };
    const recomputeCol = (x: number): void => {
      for (let y = 0; y < h; y++) {
        colCells[y] = grid[y * w + x]!;
        colLock[y] = locked[y * w + x]!;
      }
      lineEnergy(colCells, colLock, this.colAuto[x]!, out);
      colE[x] = out.energy;
      for (let y = 0; y < h; y++) colFlip[x]![y] = flipDelta(grid[y * w + x]!, out.throughF[y]!, out.throughE[y]!, out.energy);
    };
    for (let y = 0; y < h; y++) recomputeRow(y);
    for (let x = 0; x < w; x++) recomputeCol(x);
    const totalE = (): number => {
      let s = 0;
      for (let y = 0; y < h; y++) s += rowE[y]!;
      for (let x = 0; x < w; x++) s += colE[x]!;
      return s;
    };
    let energy = totalE();
    let bestEnergy = energy;
    const bestGrid = Int8Array.from(grid);
    // Repair one line: min-plus DP over its automaton with per-cell costs
    // from perpendicular flip deltas. Returns total energy delta.
    const repairRow = (y: number): number => {
      const auto = this.rowAuto[y]!;
      const S = auto.states;
      const n = w;
      workUsed += n * S;
      ensureScratch((n + 1) * S);
      const CF = scratchCF;
      CF.fill(INF, 0, (n + 1) * S);
      CF[0] = 0;
      const choice = new Int8Array(n * S);
      const choicePrev = new Int32Array(n * S).fill(-1);
      for (let i = 0; i < n; i++) {
        const v = y * w + i;
        const cur = grid[v]!;
        const dCol = colFlip[i]![y]!;
        const costF = locked[v] && cur !== FILLED ? INF : cur === FILLED ? 0 : dCol;
        const costE = locked[v] && cur !== EMPTY ? INF : cur === EMPTY ? 0 : dCol;
        const base = i * S;
        const next = (i + 1) * S;
        for (let s = 0; s < S; s++) {
          const c0 = CF[base + s]!;
          if (c0 >= INF) continue;
          const nsF = auto.transF[s]!;
          if (nsF >= 0 && c0 + costF < CF[next + nsF]!) {
            CF[next + nsF] = c0 + costF;
            choice[i * S + nsF] = FILLED;
            choicePrev[i * S + nsF] = s;
          }
          const nsE = auto.transE[s]!;
          if (nsE >= 0 && c0 + costE < CF[next + nsE]!) {
            CF[next + nsE] = c0 + costE;
            choice[i * S + nsE] = EMPTY;
            choicePrev[i * S + nsE] = s;
          }
        }
      }
      let bestS = -1;
      let bestC = INF;
      for (let s = 0; s < S; s++) {
        if (auto.accept[s] && CF[n * S + s]! < bestC) {
          bestC = CF[n * S + s]!;
          bestS = s;
        }
      }
      if (bestS < 0 || bestC >= INF) return 0;
      const completion = new Int8Array(n);
      let s = bestS;
      for (let i = n - 1; i >= 0; i--) {
        completion[i] = choice[i * S + s]!;
        s = choicePrev[i * S + s]!;
        if (s < 0) break;
      }
      const delta = bestC - rowE[y]!;
      for (let i = 0; i < n; i++) {
        const v = y * w + i;
        if (grid[v] !== completion[i]) {
          grid[v] = completion[i]!;
          recomputeCol(i);
        }
      }
      recomputeRow(y);
      return delta;
    };
    const repairCol = (x: number): number => {
      const auto = this.colAuto[x]!;
      const S = auto.states;
      const n = h;
      workUsed += n * S;
      ensureScratch((n + 1) * S);
      const CF = scratchCF;
      CF.fill(INF, 0, (n + 1) * S);
      CF[0] = 0;
      const choice = new Int8Array(n * S);
      const choicePrev = new Int32Array(n * S).fill(-1);
      for (let i = 0; i < n; i++) {
        const v = i * w + x;
        const cur = grid[v]!;
        const dRow = rowFlip[i]![x]!;
        const costF = locked[v] && cur !== FILLED ? INF : cur === FILLED ? 0 : dRow;
        const costE = locked[v] && cur !== EMPTY ? INF : cur === EMPTY ? 0 : dRow;
        const base = i * S;
        const next = (i + 1) * S;
        for (let s = 0; s < S; s++) {
          const c0 = CF[base + s]!;
          if (c0 >= INF) continue;
          const nsF = auto.transF[s]!;
          if (nsF >= 0 && c0 + costF < CF[next + nsF]!) {
            CF[next + nsF] = c0 + costF;
            choice[i * S + nsF] = FILLED;
            choicePrev[i * S + nsF] = s;
          }
          const nsE = auto.transE[s]!;
          if (nsE >= 0 && c0 + costE < CF[next + nsE]!) {
            CF[next + nsE] = c0 + costE;
            choice[i * S + nsE] = EMPTY;
            choicePrev[i * S + nsE] = s;
          }
        }
      }
      let bestS = -1;
      let bestC = INF;
      for (let s = 0; s < S; s++) {
        if (auto.accept[s] && CF[n * S + s]! < bestC) {
          bestC = CF[n * S + s]!;
          bestS = s;
        }
      }
      if (bestS < 0 || bestC >= INF) return 0;
      const completion = new Int8Array(n);
      let s = bestS;
      for (let i = n - 1; i >= 0; i--) {
        completion[i] = choice[i * S + s]!;
        s = choicePrev[i * S + s]!;
        if (s < 0) break;
      }
      const delta = bestC - colE[x]!;
      for (let i = 0; i < n; i++) {
        const v = i * w + x;
        if (grid[v] !== completion[i]) {
          grid[v] = completion[i]!;
          recomputeRow(i);
        }
      }
      recomputeCol(x);
      return delta;
    };
    let moves = 0;
    let sinceImprove = 0;
    let sideways = 0;
    const startWork = workUsed;
    const tabuUntil = new Int32Array(this.nVars);
    while (energy > 0 && workUsed <= budget) {
      moves++;
      {
        // Simulated annealing over line repairs and cell flips.
        const frac = Math.min(1, (workUsed - startWork) / Math.max(1, budget - startWork));
        const temp = 2.5 * Math.pow(0.02, frac) + 0.02;
        const savedGrid = Int8Array.from(grid);
        const savedEnergy = energy;
        let delta: number;
        if (rng() < 0.75) {
          // Repair a random conflicted line (energy-weighted).
          let totalW = 0;
          for (let y = 0; y < h; y++) totalW += rowE[y]!;
          for (let x = 0; x < w; x++) totalW += colE[x]!;
          if (totalW <= 0) break;
          let r = rng() * totalW;
          let pickRow = -1;
          let pickCol = -1;
          for (let y = 0; y < h && pickRow < 0 && pickCol < 0; y++) {
            r -= rowE[y]!;
            if (r <= 0) pickRow = y;
          }
          if (pickRow < 0) {
            for (let x = 0; x < w; x++) {
              r -= colE[x]!;
              if (r <= 0) {
                pickCol = x;
                break;
              }
            }
          }
          if (pickRow < 0 && pickCol < 0) pickRow = 0;
          delta = pickRow >= 0 ? repairRow(pickRow) : repairCol(pickCol);
        } else {
          // Flip the best non-tabu cell of a random conflicted line.
          const y = Math.floor(rng() * h);
          const x = Math.floor(rng() * w);
          let bv = -1;
          let bd = Infinity;
          if (rng() < 0.5) {
            for (let xx = 0; xx < w; xx++) {
              const v = y * w + xx;
              if (locked[v] || moves < tabuUntil[v]!) continue;
              const d = rowFlip[y]![xx]! + colFlip[xx]![y]!;
              if (d < bd) {
                bd = d;
                bv = v;
              }
            }
          } else {
            for (let yy = 0; yy < h; yy++) {
              const v = yy * w + x;
              if (locked[v] || moves < tabuUntil[v]!) continue;
              const d = rowFlip[yy]![x]! + colFlip[x]![yy]!;
              if (d < bd) {
                bd = d;
                bv = v;
              }
            }
          }
          if (bv < 0) continue;
          grid[bv] = grid[bv] === FILLED ? EMPTY : FILLED;
          tabuUntil[bv] = moves + 25;
          recomputeRow(Math.floor(bv / w));
          recomputeCol(bv % w);
          delta = bd;
        }
        energy = totalE();
        const actualDelta = energy - savedEnergy;
        if (actualDelta > 0 && rng() >= Math.exp(-actualDelta / temp)) {
          const touchedRows = new Set<number>();
          const touchedCols = new Set<number>();
          for (let v = 0; v < this.nVars; v++) {
            if (grid[v] !== savedGrid[v]) {
              touchedRows.add(Math.floor(v / w));
              touchedCols.add(v % w);
            }
          }
          grid.set(savedGrid);
          for (const y of touchedRows) recomputeRow(y);
          for (const x of touchedCols) recomputeCol(x);
          energy = savedEnergy;
        }
        if (energy < bestEnergy) {
          bestEnergy = energy;
          bestGrid.set(grid);
          sinceImprove = 0;
        } else {
          sinceImprove++;
        }
        if (sinceImprove > 4000) {
          grid.set(bestGrid);
          for (let k = 0; k < 30; k++) {
            const y = Math.floor(rng() * h);
            const x = Math.floor(rng() * w);
            const v = y * w + x;
            if (locked[v]) continue;
            grid[v] = grid[v] === FILLED ? EMPTY : FILLED;
          }
          for (let y = 0; y < h; y++) recomputeRow(y);
          for (let x = 0; x < w; x++) recomputeCol(x);
          energy = totalE();
          sinceImprove = 0;
        }
        continue;
      }
    }
    // Phases and activity from the best grid found.
    for (let v = 0; v < this.nVars; v++) this.phase[v] = bestGrid[v]!;
    for (let v = 0; v < this.nVars; v++) this.targetPhase[v] = bestGrid[v]!;
    for (let y = 0; y < h; y++) {
      recomputeRow(y);
      if (rowE[y]! > 0) for (let x = 0; x < w; x++) this.activity[y * w + x] = this.activity[y * w + x]! + 3;
    }
    for (let x = 0; x < w; x++) {
      recomputeCol(x);
      if (colE[x]! > 0) for (let y = 0; y < h; y++) this.activity[y * w + x] = this.activity[y * w + x]! + 3;
    }
    this.rebuildHeap();
    return { grid: bestGrid, energy: bestEnergy };
  }

  solve(budget: number): Int8Array | null {
    this.initPhases();
    for (let y = 0; y < this.h; y++) { this.rowInQ[y] = 1; this.rowQueue.push(y); }
    for (let x = 0; x < this.w; x++) { this.colInQ[x] = 1; this.colQueue.push(x); }
    const initConflict = this.propagate();
    if (initConflict) return null;
    if (this.trail.length >= this.nVars) {
      const grid = new Int8Array(this.nVars);
      for (let i = 0; i < this.nVars; i++) grid[i] = this.val[i]!;
      return grid;
    }
    {
      const lsBudget = workUsed + (budget - workUsed) * 0.1;
      const hint = this.localSearch2(lsBudget);
      if (hint.energy === 0) return hint.grid;
    }
    const restartBase = 100;
    let conflictsAtRestart = 0;
    let restartIndex = 1;
    const shouldRestart = (): boolean => {
      return this.conflicts - conflictsAtRestart >= restartBase * this.luby(restartIndex);
    };
    let lastProbeConflicts = 0;
    let lastVivifyConflicts = 0;
    const doRestart = (): void => {
      restartIndex++;
      conflictsAtRestart = this.conflicts;
      this.unassignTo(0);
      this.reduceClauses();
      // Seeded phase diversification: flip a few target phases so later
      // dives explore nearby assignments instead of repeating one dive.
      if (restartIndex % 3 === 0) {
        let rs = (Math.imul(restartIndex + 1, 2654435761) ^ Math.imul(this.w, 2246822519) ^ Math.imul(this.h, 3266489917)) >>> 0 || 1;
        const rng = (): number => {
          rs = (rs + 0x6d2b79f5) >>> 0;
          let t = rs;
          t = Math.imul(t ^ (t >>> 15), t | 1);
          t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
          return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
        for (let v = 0; v < this.nVars; v++) {
          if (this.targetPhase[v] !== UNKNOWN && rng() < 0.08) {
            this.targetPhase[v] = this.targetPhase[v] === FILLED ? EMPTY : FILLED;
          }
        }
      }
      if (this.conflicts - lastProbeConflicts >= 1500) {
        lastProbeConflicts = this.conflicts;
        this.probeInprocess(budget);
      }
      if (this.conflicts - lastVivifyConflicts >= 3000) {
        lastVivifyConflicts = this.conflicts;
        this.vivifyBatch();
      }
    };
    for (;;) {
      if (workUsed > budget) return null;
      const conflict = this.propagate();
      if (conflict) {
        if (this.decisionLevel() === 0) return null; // unsatisfiable (cannot happen here)
        this.handleConflict(conflict);
        if (shouldRestart()) doRestart();
        continue;
      }
      if (this.trail.length >= this.nVars) {
        // Every cell assigned and propagation is consistent: solved.
        const grid = new Int8Array(this.nVars);
        for (let i = 0; i < this.nVars; i++) grid[i] = this.val[i]!;
        return grid;
      }
      const la = this.lookahead(budget);
      if (la === 'learned') {
        if (shouldRestart()) doRestart();
        continue;
      }
      if (!la) return null;
      this.decisions++;
      workUsed += 30;
      this.trailLim.push(this.trail.length);
      this.assign(la.v, la.value, -1, -1);
    }
  }

  // Best-effort grid when the budget runs out: propagation plus share fill.
  fallback(): Int8Array {
    const grid = new Int8Array(this.nVars);
    // Reuse the propagation machinery on a fresh assignment state.
    const savedVal = Int8Array.from(this.val);
    this.val.fill(UNKNOWN);
    this.trail.length = 0;
    this.trailLim.length = 0;
    this.qhead = 0;
    this.initHashes();
    for (let y = 0; y < this.h; y++) { this.rowInQ[y] = 1; this.rowQueue.push(y); }
    for (let x = 0; x < this.w; x++) { this.colInQ[x] = 1; this.colQueue.push(x); }
    this.linePropagate();
    for (let i = 0; i < this.nVars; i++) grid[i] = this.val[i]!;
    const rowShare: Float64Array[] = [];
    for (let y = 0; y < this.h; y++) {
      const cells = this.readRow(y);
      const s = new Float64Array(this.w).fill(0.5);
      if (lineReach(cells, this.rowAuto[y]!)) lineShares(cells, this.rowAuto[y]!, s);
      rowShare.push(s);
    }
    for (let x = 0; x < this.w; x++) {
      const cells = this.readCol(x);
      const s = new Float64Array(this.h).fill(0.5);
      if (lineReach(cells, this.colAuto[x]!)) lineShares(cells, this.colAuto[x]!, s);
      for (let y = 0; y < this.h; y++) {
        const idx = y * this.w + x;
        if (grid[idx] === UNKNOWN) grid[idx] = rowShare[y]![x]! + s[y]! >= 1 ? FILLED : EMPTY;
      }
    }
    this.val.set(savedVal);
    return grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve smallest first so easy points are banked before the big puzzles
// spend the shared work budget; write an answer for every instance.
// ---------------------------------------------------------------------------

const ids = readdirSync(IN_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: readPuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')),
}));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : 1));

// Budget allocation: small and medium puzzles get sublinear area shares
// (mediums need relatively more than their area share); the big puzzles
// then split what is left with concentrated weights, smallest first, so
// an easier big puzzle gets a real chance and unused budget rolls over.
const weightOf = (area: number): number => Math.pow(area, 0.7);
const bigWeights = [0.4, 0.3, 0.18, 0.12];
let weightLeft = puzzles
  .filter((p) => p.puzzle.width * p.puzzle.height <= 2500)
  .reduce((s, p) => s + weightOf(p.puzzle.width * p.puzzle.height), 0);
let bigIndex = 0;
for (const { id, puzzle } of puzzles) {
  const area = puzzle.width * puzzle.height;
  let share: number;
  if (area <= 2500) {
    const weight = weightOf(area);
    share = weightLeft > 0 ? (TOTAL_WORK_BUDGET - workUsed) * (weight / weightLeft) * 0.3 : 0;
    weightLeft -= weight;
  } else {
    const wSum = bigWeights.slice(bigIndex).reduce((a, b) => a + b, 0);
    share = wSum > 0 ? (TOTAL_WORK_BUDGET - workUsed) * ((bigWeights[bigIndex] ?? 0.1) / wSum) : 0;
    bigIndex++;
  }
  const budget = workUsed + Math.max(share, 5_000_000);
  const solver = new Solver(puzzle);
  let grid: Int8Array;
  const w0 = workUsed;
  try {
    grid = solver.solve(budget) ?? solver.fallback();
  } catch {
    grid = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
  }
  if (DEBUG) console.error(`${id} work=${workUsed - w0} conflicts=${solver.conflicts} decisions=${solver.decisions}`);
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
