// A fast line diff that answers exactly as makefun-diff 1.0.0 does, in its patch grammar:
//
//   makefun-diff/1 old=<N> new=<M> hunks=<H> deleted=<D> inserted=<I>
//   @ <os> <ol> <ns> <nl>
//   = kept line / - deleted line / + inserted line, with a "%" line after any line
//   that ends its text without a newline.
//
// The rule (the competition's published one): a text is cut into lines after every
// "\n" (a "\r" belongs to its line; a trailing partial line is a line too, and the
// empty text has no lines). The longest common prefix of the two line sequences is
// kept, then the longest common suffix of what remains. Between them, Myers's greedy
// search runs: for d = 0, 1, 2, ... edits and each diagonal k = x - y, the furthest
// point reachable on k with d edits extends the (d-1)-point on diagonal k-1 by one
// deleted old line or the (d-1)-point on diagonal k+1 by one inserted new line,
// whichever reaches further into the old text -- the deletion when both reach the
// same point -- never stepping past either text's end and pruning no edge diagonal;
// from the reached point the path follows every line equal in both texts as far as
// it goes. The first path to reach both ends is the edit script. In the patch, each
// run of changes lists its deletions before its insertions; a hunk shows up to 3
// kept lines around its change runs, and two runs at most 6 kept lines apart share
// a hunk.
//
// How this implementation gets its speed without changing one answer: lines are
// mapped to small integer ids once per case (keyed on the split parts, with the
// one possibly-newline-less last line of each text given an id of its own), so every equality test in the search
// is an integer compare on typed arrays; the search keeps, for every d, a snapshot
// of the furthest reached old position per diagonal, and afterwards walks the
// snapshots back from the far end, re-deriving at each level the very choice the
// forward pass made, which reproduces the greedy script run for run. Nothing is
// cached between calls: each case is answered alone.

// Run kinds in an edit script.
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

// Snapshot marker for a diagonal no path reaches at that many edits.
const UNREACHED = -2;

/**
 * The edit script of the middle segments a (old ids) and b (new ids), as runs
 * [kind, count] in order. The forward pass stores one snapshot per edit count d:
 * snapshot d holds, per diagonal k = -d..d in steps of 2, how many old lines the
 * furthest path with d edits has consumed after following its run of equal lines.
 */
function middleRuns(a, b) {
  const n = a.length;
  const m = b.length;
  const levels = [];

  // d = 0: no edits yet, just the opening run of equal lines.
  let x = 0;
  while (x < n && x < m && a[x] === b[x]) x++;
  levels.push(Int32Array.of(x));
  let total = -1;
  if (x >= n && x >= m) total = 0;

  for (let d = 1; total < 0 && d <= n + m; d++) {
    const prev = levels[d - 1];
    const cur = new Int32Array(d + 1);
    let k = -d;
    // prev[j] of this iteration is prev[j - 1] of the next: carry it along.
    let add = prev[0];
    for (let j = 0; j <= d; j++, k += 2) {
      const rem = j > 0 ? prev[j - 1] : UNREACHED;
      if (j < d) add = prev[j];
      const canRemove = rem !== UNREACHED && rem < n;
      const canAdd = add !== UNREACHED && add - (k + 1) < m;
      if (!canRemove && !canAdd) {
        cur[j] = UNREACHED;
        continue;
      }
      // Furthest into the old text wins; the deletion when both reach one point.
      // (Compared as the old positions the two moves land on: rem, resp. add - 1.)
      let nx = canRemove && (!canAdd || rem >= add - 1) ? rem + 1 : add;
      let y = nx - k;
      while (nx < n && y < m && a[nx] === b[y]) {
        nx++;
        y++;
      }
      cur[j] = nx;
      if (nx >= n && y >= m) {
        total = d;
        break;
      }
    }
    levels.push(cur);
  }
  if (total < 0) throw new Error('the search ended without reaching both ends');

  // Walk the snapshots back from the far end. At each level the forward choice is
  // re-derived from the stored (d-1)-snapshot, so the walk retraces the winning
  // path exactly: the run of equal lines it ends with, then its one edit.
  const kinds = [];
  const counts = [];
  let px = n;
  let py = m;
  for (let d = total; d >= 1; d--) {
    const k = px - py;
    const j = (k + d) / 2;
    const prev = levels[d - 1];
    const rem = j > 0 ? prev[j - 1] : UNREACHED;
    const add = j < d ? prev[j] : UNREACHED;
    const canRemove = rem !== UNREACHED && rem < n;
    const canAdd = add !== UNREACHED && add - (k + 1) < m;
    if (canRemove && (!canAdd || rem >= add - 1)) {
      const snake = px - (rem + 1);
      if (snake > 0) {
        kinds.push(KEEP);
        counts.push(snake);
      }
      kinds.push(DELETE);
      counts.push(1);
      px = rem;
      py = rem - (k - 1);
    } else {
      const snake = px - add;
      if (snake > 0) {
        kinds.push(KEEP);
        counts.push(snake);
      }
      kinds.push(INSERT);
      counts.push(1);
      px = add;
      py = add - (k + 1);
    }
  }
  if (px > 0) {
    kinds.push(KEEP);
    counts.push(px);
  }

  // The walk collected the script back to front; flip it, merging neighbours of
  // one kind into a single run.
  const runs = [];
  for (let i = kinds.length - 1; i >= 0; i--) {
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kinds[i]) lastRun[1] += counts[i];
    else runs.push([kinds[i], counts[i]]);
  }
  return runs;
}

/** One line of the patch: its op and text, plus the "%" line when it had no newline. */
function pushLine(out, op, parts, i) {
  if (i < parts.length - 1) out.push(op + parts[i] + '\n');
  else out.push(op + parts[i] + '\n%\n');
}

/** makefun-diff 1.0.0's patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('the input must be an object { old, new } of two strings');
  }
  // A text's lines are its split('\n') parts: every part but the last is a line
  // with its "\n"; the last part is a line too when it is not empty (a text that
  // ends in "\n" has no extra line, and the empty text has none). Ids are keyed
  // on the parts; the one line that can lack its newline -- a text's last line --
  // is fixed up below so it never shares an id with a terminated line.
  const aParts = input.old.split('\n');
  const bParts = input.new.split('\n');
  const n = aParts.length - (aParts[aParts.length - 1] === '' ? 1 : 0);
  const m = bParts.length - (bParts[bParts.length - 1] === '' ? 1 : 0);

  // One shared id space per case: equal lines (code unit for code unit, newline
  // included) get one id, so the search compares integers, never strings.
  const idOf = new Map();
  const A = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = aParts[i];
    let v = idOf.get(s);
    if (v === undefined) {
      v = idOf.size;
      idOf.set(s, v);
    }
    A[i] = v;
  }
  const B = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    const s = bParts[i];
    let v = idOf.get(s);
    if (v === undefined) {
      v = idOf.size;
      idOf.set(s, v);
    }
    B[i] = v;
  }
  // The bare last lines: a last part that is not empty is a line without its
  // newline, equal only to the other text's bare last line when the parts match.
  const aBare = n > 0 && aParts[aParts.length - 1] !== '';
  const bBare = m > 0 && bParts[bParts.length - 1] !== '';
  if (aBare || bBare) {
    if (aBare && bBare && aParts[aParts.length - 1] === bParts[bParts.length - 1]) {
      const v = idOf.size;
      A[n - 1] = v;
      B[m - 1] = v;
    } else {
      if (aBare) A[n - 1] = idOf.size + (bBare ? 1 : 0);
      if (bBare) B[m - 1] = idOf.size;
    }
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  for (const r of middleRuns(A.subarray(prefix, n - suffix), B.subarray(prefix, m - suffix))) runs.push(r);
  if (suffix > 0) runs.push([KEEP, suffix]);

  // The change runs: each a stretch of deletions and insertions between two kept
  // lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const [kind, count] of runs) {
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 6 kept lines apart share one; a hunk shows up
  // to 3 kept lines before and after its runs.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      while (at < c.o) {
        pushLine(out, '=', aParts, at);
        at++;
      }
      for (let i = 0; i < c.dels; i++) pushLine(out, '-', aParts, c.o + i);
      for (let i = 0; i < c.ins; i++) pushLine(out, '+', bParts, c.p + i);
      at = c.o + c.dels;
    }
    while (at < oldEnd) {
      pushLine(out, '=', aParts, at);
      at++;
    }
  }
  return out.join('');
}
