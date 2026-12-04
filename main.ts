// Undervisited Radar — rank the next Roblox breakout.
//
// Reads one snapshot of Roblox games and writes {"ranked":[ids]}: at most 10 ids of
// eligible games (snapshot visits < 25,000), likeliest to break out first, where a
// breakout means the game's next-30-day visits reach 100,000.
//
// Approach (see README.md):
//   1. Dead-week gate — if the mature catalogue is shrinking, write an empty list.
//   2. Every eligible game gets a learned score: a ridge regression of
//      log(next-30-day daily average) on features that are first turned into
//      within-week percentile ranks, so a game is judged against that week's field.
//   3. The breadth of growth across the week decides how many picks the week can
//      support (quiet / normal / viral), which sets k.
//
// Usage: node main.ts [inputPath] [outputPath]
//   defaults: /input/<id>.in -> /output/<id>.out

import { readFileSync, writeFileSync, readdirSync } from 'node:fs';

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const MAX_VISITS = 25000;
const MAX_DAYS = 60;
const MAX_PICKS = 10;

// ---------------------------------------------------------------- I/O

function resolvePaths(): { inPath: string; outPath: string } {
  const [argIn, argOut] = process.argv.slice(2);
  if (argIn) {
    const id = (argIn.split('/').pop() ?? argIn).replace(/\.in$/, '');
    return { inPath: argIn, outPath: argOut ?? `/output/${id}.out` };
  }
  const files = readdirSync('/input').filter((f) => f.endsWith('.in')).sort();
  if (files.length === 0) throw new Error('no input file under /input');
  return { inPath: `/input/${files[0]}`, outPath: `/output/${files[0].replace(/\.in$/, '.out')}` };
}

// ---------------------------------------------------------------- helpers

const ln = (x: number): number => Math.log(x);

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function quantile(xs: number[], p: number): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const i = (s.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo] * (1 - (i - lo)) + s[hi] * (i - lo);
}

const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// The daily counts that actually happened since release, oldest first.
function validSeries(g: Game): number[] {
  const n = Math.min(14, Math.max(0, Math.floor(g.days_since_release)));
  let xs = Array.isArray(g.daily_visits) ? g.daily_visits.slice(Math.max(0, 14 - n)) : [];
  let start = 0;
  while (start < xs.length - 1 && !(xs[start] > 0)) start++;
  xs = xs.slice(start);
  return xs.map((x) => (Number.isFinite(x) ? Math.max(0, x) : 0));
}

// OLS slope of ln(1+x) against the day index over the last w counts.
function olsSlope(xs: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const ys = xs.map((x) => ln(1 + x));
  const mx = (n - 1) / 2;
  const my = sum(ys) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

// Theil–Sen: median of pairwise slopes, then a median residual baseline. Robust to a
// single spike day, which least squares is not.
function theilSen(xs: number[], w: number): { level: number; slope: number } {
  const v = xs.slice(-w);
  if (v.length < 3) return { level: v.length ? ln(1 + v[v.length - 1]) : 0, slope: 0 };
  const ys = v.map((x) => ln(1 + x));
  const ds: number[] = [];
  for (let i = 0; i < ys.length; i++) {
    for (let j = i + 1; j < ys.length; j++) ds.push((ys[j] - ys[i]) / (j - i));
  }
  const slope = median(ds);
  const res = ys.map((y, i) => y - slope * i);
  return { level: median(res) + slope * (ys.length - 1), slope };
}

// ---------------------------------------------------------------- features

type Row = {
  g: Game;
  score: number;
  ts: number;
  tsSlope: number;
  fav: number;
  sess: number;
  logAcc: number;
  logVis: number;
  maxMed: number;
  ratio: number;
  g3: number;
  spike: number;
  days: number;
  sl14: number;
};

function makeRow(g: Game): Row {
  const v = validSeries(g);
  const last = v.length ? v[v.length - 1] : 0;
  const { level: ts, slope: tsSlope } = theilSen(v, 10);
  const days = Number(g.days_since_release) || 0;
  const visits = Number(g.visits) || 0;
  const avgDaily = visits / Math.max(1, days);
  const last7 = v.slice(-7);
  const prev = v.length > 1 ? v.slice(0, -1).slice(-7) : [];
  const base = prev.length ? median(prev) : last;
  const last3 = v.slice(-3);
  const prev3 = v.slice(-6, -3);
  const spikiness = last7.length
    ? ln((Math.max(...last7) + 1) / (median(last7) + 1))
    : 0;

  return {
    g,
    score: 0,
    ts,
    tsSlope,
    fav: (Number(g.favorites) || 0) / Math.max(1, visits),
    sess: Math.min(30, Number(g.avg_session_min) || 0) / 10,
    logAcc: ln(Math.max(1e-3, last / Math.max(1e-9, avgDaily))),
    logVis: ln(1 + visits),
    maxMed: spikiness,
    ratio: ln((last + 1) / (base + 1)),
    g3: clamp(ln((sum(last3) + 3) / (sum(prev3) + 3)), 0, 1.6),
    spike: Math.max(0, ln((last + 1) / (base + 1) / 2)),
    days,
    sl14: olsSlope(v.slice(-14)),
  };
}

// Percentile rank in [0,1] among the week's eligible games; ties share a rank.
function percentileMap(rows: Row[], value: (r: Row) => number): Map<string, number> {
  const sorted = rows.map((r) => ({ id: r.g.id, v: value(r) })).sort((a, b) => a.v - b.v || (a.id < b.id ? -1 : 1));
  const out = new Map<string, number>();
  const n = sorted.length;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && sorted[j + 1].v === sorted[i].v) j++;
    const rank = (i + j) / 2;
    for (let k = i; k <= j; k++) out.set(sorted[k].id, (rank + 0.5) / n);
    i = j + 1;
  }
  return out;
}

// ---------------------------------------------------------------- model

// Ridge fit of ln(next-30-day daily average) on within-week percentile features,
// coefficients baked from the practice weeks.
const COEF = {
  intercept: 2.9482,
  ts: 2.2546,
  tsSlope: 0.5944,
  fav: 0.2443,
  sess: 0.2872,
  logAcc: -0.2067,
  logVis: 1.8386,
  maxMed: 0.0844,
  ratio: 0.2778,
  g3: 0.7044,
  spike: -0.1173,
  d3: 0.1339,
  d14: 0.0999,
  tsD3: -0.0219,
  tsD14: -0.0394,
};
// Raw-unit corrections that keep the model from chasing unproven momentum.
const RAW_ACC = 0.4; // credit for running above the game's own lifetime pace
const RAW_SPIKY = -0.25; // penalty for a top-heavy recent window

function applyScores(rows: Row[]): void {
  if (rows.length === 0) return;
  const pts = percentileMap(rows, (r) => r.ts);
  const psl = percentileMap(rows, (r) => r.tsSlope);
  const pfav = percentileMap(rows, (r) => r.fav);
  const pses = percentileMap(rows, (r) => r.sess);
  const pacc = percentileMap(rows, (r) => r.logAcc);
  const pvis = percentileMap(rows, (r) => r.logVis);
  const pmm = percentileMap(rows, (r) => r.maxMed);
  const prat = percentileMap(rows, (r) => r.ratio);
  const pg3 = percentileMap(rows, (r) => r.g3);
  const pspk = percentileMap(rows, (r) => r.spike);
  for (const r of rows) {
    const id = r.g.id;
    r.score =
      COEF.intercept +
      COEF.ts * (pts.get(id) ?? 0) +
      COEF.tsSlope * (psl.get(id) ?? 0) +
      COEF.fav * (pfav.get(id) ?? 0) +
      COEF.sess * (pses.get(id) ?? 0) +
      COEF.logAcc * (pacc.get(id) ?? 0) +
      COEF.logVis * (pvis.get(id) ?? 0) +
      COEF.maxMed * (pmm.get(id) ?? 0) +
      COEF.ratio * (prat.get(id) ?? 0) +
      COEF.g3 * (pg3.get(id) ?? 0) +
      COEF.spike * (pspk.get(id) ?? 0) +
      COEF.d3 * (r.days <= 3 ? 1 : 0) +
      COEF.d14 * (r.days >= 4 && r.days <= 14 ? 1 : 0) +
      COEF.tsD3 * r.ts * (r.days <= 3 ? 1 : 0) +
      COEF.tsD14 * r.ts * (r.days >= 4 && r.days <= 14 ? 1 : 0) +
      RAW_ACC * r.logAcc +
      RAW_SPIKY * r.maxMed;
  }
}

// ---------------------------------------------------------------- week reading

type Tier = 'dead' | 'quiet' | 'normal' | 'viral';

function deadWeek(games: Game[]): boolean {
  const mature = games.filter((g) => Number(g.days_since_release) > 45 && Number(g.visits) >= 5000);
  if (mature.length < 20) return false;
  let first = 0;
  let last = 0;
  for (const g of mature) {
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    first += Number(d[0]) || 0;
    last += Number(d[13]) || 0;
  }
  if (!(first > 0)) return false;
  return last / first < 1.0;
}

// Breadth of growth across the week: mean plus upper-quartile slope of ln(1+x).
function weekTier(rows: Row[]): Tier {
  if (rows.length === 0) return 'dead';
  const slopes = rows.map((r) => r.sl14);
  const mean = sum(slopes) / slopes.length;
  const breadth = mean + quantile(slopes, 0.75);
  if (breadth >= 0.17) return 'viral';
  if (breadth >= 0.11) return 'normal';
  return 'quiet';
}

const PICKS: Record<Tier, number> = { dead: 0, quiet: 2, normal: 6, viral: 10 };

// ---------------------------------------------------------------- main

function rank(games: Game[]): string[] {
  if (deadWeek(games)) return [];

  const eligible = games.filter(
    (g) => Number(g.visits) < MAX_VISITS && Number(g.days_since_release) <= MAX_DAYS,
  );
  if (eligible.length === 0) return [];
  const rows = eligible.map(makeRow);
  applyScores(rows);

  rows.sort((a, b) => b.score - a.score || (a.g.id < b.g.id ? -1 : a.g.id > b.g.id ? 1 : 0));
  const k = Math.min(MAX_PICKS, PICKS[weekTier(rows)]);
  return rows.slice(0, k).map((r) => r.g.id);
}

function main(): void {
  const { inPath, outPath } = resolvePaths();
  const snapshot = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const ranked = rank(Array.isArray(snapshot.games) ? snapshot.games : []);
  writeFileSync(outPath, JSON.stringify({ ranked }));
}

main();
