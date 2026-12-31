// SPDX-License-Identifier: MIT
// Read-only evidence check. The trusted matrix digest and candidate come from the caller.
import {spawnSync} from 'node:child_process';
import {createHash, hash} from 'node:crypto';
import {createReadStream, readFileSync, realpathSync, statSync} from 'node:fs';
import {dirname, isAbsolute, relative, resolve, sep} from 'node:path';
import {parseArgs} from 'node:util';

const usage = [
  'node tools/qualification.mjs <matrix.json> <results.json> --digest <sha256> --candidate <commit> [--json]',
  'node tools/qualification.mjs <matrix.json> --matrix-only --digest <sha256> [--json]',
  'Use the independently reviewed digest. See docs/engineering/qualification-check.md.'
].join('\n');
const route = ['backend', 'configuration', 'workload', 'requested', 'active', 'control', 'input'];
const commit = /^[0-9a-f]{40}$/;
const digest = /^[0-9a-f]{64}$/;
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const label = value => typeof value === 'string' && value.trim().length > 0;
const measure = value => Number.isFinite(value) && value >= 0;
const matches = (value, pattern) => typeof value === 'string' && pattern.test(value);
const date = value => matches(value, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$/) && Number.isFinite(Date.parse(value));

function check(valid, message) {
  if (!valid) throw new Error(message);
}
function same(row, expected, fields) {
  for (const field of fields) check(row[field] === expected[field], 'mismatched ' + field);
}

const bounds = {
  min: (value, limit) => value >= limit,
  max: (value, limit) => value <= limit,
  lt: (value, limit) => value < limit,
};
function limits(rules, metrics) {
  check(object(rules), 'expected metric limits');
  for (const [name, rule] of Object.entries(rules)) {
    check(label(name) && object(rule) && Object.keys(rule).length, 'invalid rule for ' + name);
    for (const [op, threshold] of Object.entries(rule)) {
      check(Object.hasOwn(bounds, op) && Number.isFinite(threshold), 'invalid limit for ' + name);
      if (metrics) check(Number.isFinite(metrics[name]) && bounds[op](metrics[name], threshold),
        name + ' must satisfy ' + op + ' ' + threshold);
    }
  }
}

function expected(matrix) {
  check(matrix.version === 1 && matches(matrix.base, commit) && Array.isArray(matrix.cases) &&
    matrix.cases.length, 'expected version 1 matrix, base SHA and cases');
  const cells = new Map(), pairs = new Map();
  for (const cell of matrix.cases) {
    const {id, kind, adapter, timing, exclusion, artifacts = []} = cell;
    check(label(id) && !cells.has(id), 'invalid or duplicate case ' + id);
    check(['final', 'transition', 'exercise'].includes(kind) && route.every(key => label(cell[key])) &&
      matches(cell.input, digest), id + ' needs a complete route and input digest');
    if (adapter !== undefined)
      check(label(adapter) && !/unknown|software|swiftshader|llvmpipe|\bwarp\b|basic render/i.test(adapter),
        id + ' needs an actual hardware adapter');
    check(cell.review === undefined || typeof cell.review === 'boolean', id + ' invalid review requirement');
    check(Array.isArray(artifacts) && artifacts.every(label), id + ' invalid artifact names');
    limits(cell.limits === undefined ? {} : cell.limits);
    if (timing !== undefined) {
      check(label(timing) && adapter && kind === 'final' && !exclusion &&
        ['baseline', 'candidate'].includes(cell.control), id + ' invalid timing control');
      const pair = pairs.get(timing) ?? {};
      check(!pair[cell.control], 'duplicate timing control ' + timing);
      pair[cell.control] = cell;
      pairs.set(timing, pair);
    }
    if (cell.sequence !== undefined)
      check(Array.isArray(cell.sequence) && cell.sequence.length > 1 && cell.sequence.every(label) &&
        cell.sequence.at(-1) === cell.active, id + ' invalid recovery sequence');
    cells.set(id, cell);
  }
  for (const cell of cells.values()) {
    const {id, kind, exclusion} = cell;
    if (exclusion === undefined) continue;
    const controls = exclusion?.controls;
    check(kind === 'final' && label(exclusion?.rule) && Array.isArray(controls) &&
      controls.length && new Set(controls).size === controls.length,
      id + ' needs a declared capability rule and distinct control IDs');
    for (const reference of controls) {
      const fallback = cells.get(reference);
      check(fallback?.kind === 'final' && !fallback.exclusion && fallback.active !== fallback.requested &&
        ['backend', 'adapter', 'configuration', 'workload', 'input', 'requested'].every(
          field => fallback[field] === cell[field]),
        id + ' needs a required fallback or refusal for ' + reference);
    }
  }
  for (const [id, {baseline, candidate}] of pairs) {
    check(baseline && candidate, id + ' needs both timing controls');
    same(candidate, baseline, ['backend', 'adapter', 'configuration', 'workload', 'input', 'requested', 'active']);
  }
  return cells;
}

// Nearest rank over the submitted frame samples, independently of summary numbers.
function performance(raw) {
  const {cpuMs, gpuMs, warmup, payloadBytes} = raw;
  check(Number.isSafeInteger(warmup) && warmup >= 60 && Array.isArray(cpuMs) &&
    Array.isArray(gpuMs) && cpuMs.length === gpuMs.length && cpuMs.length >= 360,
    'expected 60 warmup and at least 360 paired measured frames');
  check(Number.isSafeInteger(payloadBytes) && payloadBytes > 0 && payloadBytes < 2 ** 30, 'GPU payload limit');
  const metrics = {payloadBytes, warmup, frames:cpuMs.length};
  for (const [name, samples] of [['cpu', cpuMs], ['gpu', gpuMs]]) {
    check(samples.every(measure), 'invalid ' + name + ' samples');
    const ordered = samples.toSorted((a, b) => a - b);
    for (const p of [95, 99]) metrics[name + 'P' + p] = ordered[Math.ceil(ordered.length * p / 100) - 1];
  }
  limits({gpuP95:{max:16.67}, gpuP99:{lt:20}, cpuP95:{max:4}, cpuP99:{max:8}}, metrics);
  return metrics;
}

async function evidence(root, artifacts, required) {
  check(object(artifacts), 'missing artifacts');
  for (const name of required) check(Object.hasOwn(artifacts, name), 'missing artifact ' + name);
  const documents = new Map();
  for (const [name, entry] of Object.entries(artifacts)) {
    check(label(entry?.path) && !isAbsolute(entry.path) && matches(entry.sha256, digest),
      'invalid path or hash for ' + name);
    const file = realpathSync(resolve(root, entry.path));
    const local = relative(root, file);
    const stat = statSync(file);
    check(!isAbsolute(local) && !local.startsWith('..' + sep) && stat.isFile() &&
      stat.size > 0, 'expected nonempty file within evidence folder for ' + name);
    const sha = createHash('sha256');
    if (['raw', 'review', 'deletion'].includes(name)) {
      const bytes = readFileSync(file);
      sha.update(bytes);
      documents.set(name, JSON.parse(bytes));
    } else {
      for await (const chunk of createReadStream(file)) sha.update(chunk);
    }
    check(sha.digest('hex') === entry.sha256, 'changed artifact ' + name);
  }
  return documents;
}

function ancestor(earlier, later) {
  return spawnSync('git', ['merge-base', '--is-ancestor', earlier, later]).status === 0;
}

// File contents at a revision, or null without a file there. A Git error is never absence.
function source(revision, path) {
  const git = (...args) => {
    const {status, stdout} = spawnSync('git', ['--literal-pathspecs', ...args],
      {encoding:'utf8', maxBuffer:2 ** 28});
    check(status === 0, 'cannot read ' + path + ' at ' + revision);
    return stdout;
  };
  const [, blob] = git('ls-tree', '--full-tree', revision, '--', path).match(/^\d+ blob (\w+)\t/) ?? [];
  return blob ? git('cat-file', 'blob', blob) : null;
}

function transition(proof, {edges}, base, candidate, git) {
  const {sha, removed, sites} = proof;
  check(sha !== base, 'transition needs a mixed revision after the base');
  check(proof.candidate === candidate && proof.absent === true && label(proof.command) &&
    matches(removed, commit) && removed !== sha && git.ancestor(base, sha) &&
    git.ancestor(sha, removed) && git.ancestor(removed, candidate),
    'invalid transition or removal lineage, verify the proof and local Git history');
  check(Array.isArray(sites) && sites.length, 'deletion needs at least one removed site');
  for (const site of sites) {
    const {path, text} = site ?? {};
    check(label(path) && !isAbsolute(path) && !path.includes('\\') &&
      path.split('/').every(part => !['', '.', '..'].includes(part)) &&
      label(text) && text.replace(/\s/g, '').length >= 12,
      'removed site needs a repository path and at least 12 visible characters of its text');
    for (const [revision, present] of [[sha, true], [removed + '^', true], [removed, false], [candidate, false]])
      check((git.source(revision, path)?.includes(text) ?? false) === present,
        'removed text ' + (present ? 'missing from ' : 'still in ') + path + ' at ' + revision);
  }
  const directions = ['old-to-new', 'new-to-old'];
  check(Array.isArray(edges) && directions.every(name => edges.some(edge => edge?.direction === name)),
    'transition needs edges in both directions');
  check(edges.every(edge => directions.includes(edge?.direction) &&
    sites.some(({path, text}) => edge.path === path && edge.text === text)),
    'transition edge has an unknown removed site or direction');
}

async function verifyTrial(cell, row, root, base, candidate, git) {
  const {kind, adapter, timing} = cell;
  same(row, cell, route);
  const required = ['raw', ...(cell.artifacts ?? [])];
  if (cell.review || kind !== 'final') required.push('review');
  if (kind === 'transition') required.push('deletion');
  if (kind === 'exercise') required.push('patch');
  const docs = await evidence(root, row.artifacts, required);
  const raw = docs.get('raw');
  same(raw, row, ['id', ...route, 'trial', 'sha', 'command', 'build', 'script', 'operator', 'at', 'status', 'adapter']);
  check(row.status === 'passed' && label(row.command) && label(row.operator) && date(row.at) &&
    matches(row.build, digest) && matches(row.script, digest) && matches(row.sha, commit),
    'need a passed result, command, operator, timestamp, build and script hashes and tested SHA');
  if (adapter) check(row.adapter === adapter && raw.software === false, 'wrong or unverified hardware adapter');
  if (cell.sequence) check(Array.isArray(raw.sequence) && raw.sequence.length === cell.sequence.length &&
    cell.sequence.every((value, i) => value === raw.sequence[i]), 'wrong recovery sequence');
  if (row.active !== row.requested) check(label(raw.reason), 'missing fallback reason');
  if (kind === 'transition') {
    const proof = docs.get('deletion');
    same(proof, row, ['id', 'sha']);
    transition(proof, raw, base, candidate, git);
  } else {
    check(row.sha === (timing && row.control === 'baseline' ? base : candidate), 'wrong tested revision');
    if (kind === 'exercise') check(raw.base === candidate && raw.isolated === true && raw.unchanged === true &&
      raw.patch === row.artifacts.patch.sha256,
      'exercise needs an isolated patch based on the unchanged candidate');
  }
  const observed = timing ? performance(raw) : {};
  limits(cell.limits ?? {}, {...raw.metrics, ...observed});
  if (docs.has('review')) {
    const review = docs.get('review');
    same(review, row, ['id', 'trial', 'sha']);
    for (const [name, artifact] of Object.entries(row.artifacts)) {
      if (name !== 'review') check(review.hashes?.[name] === artifact.sha256, 'stale review of ' + name);
    }
    check(review.candidate === candidate && review.raw === row.artifacts.raw.sha256 &&
      label(review.reviewer) && review.reviewer.trim().toLowerCase() !== row.operator.trim().toLowerCase() &&
      date(review.at) && Date.parse(review.at) >= Date.parse(row.at) &&
      review.verdict === 'passed' && review.open === 0, 'missing, stale or unresolved independent review');
  }
  return observed;
}

export async function verify(matrixPath, resultsPath, options) {
  const bytes = readFileSync(matrixPath);
  const pin = hash('sha256', bytes);
  check(pin === options.digest?.toLowerCase(), 'missing or incorrect independently pinned matrix digest');
  const matrix = JSON.parse(bytes);
  const cells = expected(matrix);
  const trials = new Map();
  for (const cell of cells.values()) {
    if (!cell.exclusion) trials.set(cell.id, new Set(cell.timing ? [1,2,3] : [1]));
  }
  const summary = {cases:cells.size, excluded:cells.size - trials.size, digest:pin};
  if (options.matrixOnly) return {...summary, mode:'matrix'};
  const {candidate} = options;
  const results = JSON.parse(readFileSync(resultsPath));
  check(matches(candidate, commit) && results.version === 1 && results.candidate === candidate &&
    Array.isArray(results.records), 'expected version 1 results for the supplied candidate');
  const root = realpathSync(dirname(resultsPath));
  const order = new Map();
  for (const row of results.records) {
    const key = row.id + ' trial ' + row.trial;
    check(trials.get(row.id)?.delete(row.trial), 'unexpected or duplicate ' + key);
    const cell = cells.get(row.id);
    try {
      row.observed = await verifyTrial(cell, row, root, matrix.base, candidate, {ancestor, source, ...options});
    } catch (error) {
      throw new Error(key + ': ' + error.message);
    }
    if (cell.timing) {
      const sequence = order.get(cell.timing) ?? [];
      sequence.push(row);
      order.set(cell.timing, sequence);
    }
  }
  for (const [id, missing] of trials) check(!missing.size, 'missing ' + id + ' trials ' + [...missing]);
  for (const [id, sequence] of order) {
    sequence.sort((a,b) => Date.parse(a.at) - Date.parse(b.at));
    sequence.forEach((row, i) => {
      const prev = sequence[i - 1];
      check(row.trial === 1 + Math.floor(i / 2) &&
        (!prev || (prev.control !== row.control && Date.parse(prev.at) < Date.parse(row.at))),
        id + ' needs alternating timing trials in chronological order');
    });
    // Compare matched trials only. One slow sample is a diagnostic, two
    // increases larger than the entire control spread need investigation.
    const group = control => sequence.filter(row => row.control === control);
    const before = group('baseline'), after = group('candidate');
    for (const key of ['cpuP95', 'gpuP95']) {
      const baseline = before.map(row => row.observed[key]);
      const noise = Math.max(...baseline) - Math.min(...baseline);
      const slower = after.filter((row, i) => row.observed[key] - baseline[i] > noise);
      check(slower.length < 2, id + ' repeated ' + key + ' regression beyond baseline spread');
    }
  }
  return {...summary, mode:'results', candidate, trials:results.records.length};
}

if (import.meta.main) {
  try {
    const {values, positionals} = parseArgs({allowPositionals:true, options:{
      candidate:{type:'string'}, digest:{type:'string'}, 'matrix-only':{type:'boolean'},
      json:{type:'boolean'}, help:{type:'boolean', short:'h'}
    }});
    if (values.help) console.log(usage);
    else {
      const matrixOnly = values['matrix-only'];
      check(positionals.length === (matrixOnly ? 1 : 2) && !!values.digest &&
        (matrixOnly ? !values.candidate : !!values.candidate), usage);
      const report = await verify(positionals[0], positionals[1], {...values, matrixOnly});
      console.log(values.json ? JSON.stringify(report) :
        (matrixOnly ? 'Validated matrix' : 'Verified ' + report.trials + ' trials for ' + report.candidate) +
        ' (' + report.cases + ' cases, ' + report.excluded + ' exclusions)');
    }
  } catch (error) {
    console.error(process.argv.includes('--json') ? JSON.stringify({error:error.message}) : error.message);
    process.exitCode = 1;
  }
}
