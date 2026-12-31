// SPDX-License-Identifier: MIT
// Does a change to the engine leave a game alone that does not use it? Opens the same game, built for browsers with two
// engines, and compares what it loads, what it makes on the graphics card, how soon it shows and how long its frames take.
//   node same-start.mjs <web build with the engine before> <web build with this one> [--starts=8] [--runs=6] [--frames=300]
// A web build is the folder that ./dev build --web makes, `player` in its build folder. More, fewer or other files, buffers
// and textures fail. Bytes and times are only printed. A start is cold: every program gets other numbers in each start, by
// less than one sees, so that neither the browser nor the system has it from the last one. --starts=0 and --runs=0 leave
// the times out. Measure on a computer that does nothing else. Needs Playwright, see PLAYWRIGHT_PATH.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'node:net';
import { join, resolve } from 'node:path';
import { brotliCompressSync, constants, gzipSync } from 'node:zlib';
import { runWebMeasure } from '../starter/browser.mjs';
import { WARM_FRAMES, compareRuns, readRun } from '../starter/measure.mjs';

const args = process.argv.slice(2), option = (name, otherwise) => Number(args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? otherwise);
const [before, now] = args.filter((a) => !a.startsWith('--')), starts = option('starts', 8), runs = option('runs', 6), frames = option('frames', 300);
if (!before || !now) {
  console.error('Usage: node same-start.mjs <web build with the engine before> <web build with this one> [--starts=8] [--runs=6] [--frames=300]');
  process.exit(2);
}
const players = { before: resolve(before), now: resolve(now) }, width = 1280, height = 720;
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || 'playwright');

// Runs in the page before anything else.
function watch(seed) {
  const seen = (window.seen = { things: {}, modules: 0, letters: 0, longest: 0, shown: 0 }), device = GPUDevice.prototype;
  const add = (what, name) => { (seen.things[what] ??= []).push(name || 'without a name'); };
  for (const [make, say] of [
    ['createBuffer', (d) => `buffer of ${d.size} bytes, usage ${d.usage}`],
    ['createTexture', (d) => `texture of ${JSON.stringify(d.size)} ${d.format}, ${d.mipLevelCount ?? 1} levels, ${d.sampleCount ?? 1} samples, usage ${d.usage}`],
  ]) {
    const create = device[make];
    device[make] = function (d) { if (!seen.shown) add(say(d), d.label); return create.call(this, d); };
  }
  const module = device.createShaderModule;
  device.createShaderModule = function (d) {
    let left = 4;
    const code = d.code.replace(/\b0\.\d{9,}f\b/g, (number) => left-- > 0 ? `${(parseFloat(number) * (1 + (seed + 1) * 1.3e-7)).toPrecision(12)}f` : number);
    if (!seen.shown) ++seen.modules, seen.letters += d.code.length;
    return module.call(this, { ...d, code });
  };
  for (const make of ['createRenderPipelineAsync', 'createComputePipelineAsync']) {
    const create = device[make];
    device[make] = async function (d) {
      const from = performance.now(), made = await create.call(this, d);
      if (!seen.shown) seen.longest = Math.max(seen.longest, performance.now() - from);
      return made;
    };
  }
  const look = () => {
    if (window.game?.frames && document.getElementById('cover')?.hidden) seen.shown = performance.now();
    else requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}
async function start(player, seed) {
  const port = await new Promise((done) => { const probe = createServer().listen(0, '127.0.0.1', () => { const { port } = probe.address(); probe.close(() => done(port)); }); });
  const server = spawn(process.execPath, [resolve(import.meta.dirname, '../../tools/serve.mjs'), String(port), player]), files = new Set();
  const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--force-high-performance-gpu', ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : [])] });
  try {
    const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
    page.on('response', (r) => { const { protocol, pathname } = new URL(r.url()), path = decodeURIComponent(pathname); if (r.ok() && protocol === 'http:') files.add(path.endsWith('/') ? `${path}index.html` : path); });
    await page.addInitScript(watch, seed);
    for (let tries = 0; ; ++tries) try { await page.goto(`http://127.0.0.1:${port}/?quality=high`); break; } catch (error) {
      if (tries === 20) throw error;
      await new Promise((done) => setTimeout(done, 100));
    }
    await page.waitForFunction(() => window.seen.shown || window.game?.error, null, { timeout: 120_000 });
    const [seen, error] = await page.evaluate(() => [window.seen, window.game.error]);
    assert.ok(!error, `${player}: ${error}`);
    return { ...seen, files: [...files].sort() };
  } finally {
    await browser.close();
    server.kill();
  }
}

const failed = [], first = {}, kB = (bytes) => `${(bytes / 1000).toFixed(1)} kB`;
let seed = Math.floor(Math.random() * 1e5);
for (const [name, player] of Object.entries(players)) first[name] = await start(player, seed++);

// The files of a visit up to the first picture.
const names = (list) => new Set(list), more = (a, b) => [...names(a)].filter((x) => !names(b).has(x));
const weigh = (name) => first[name].files.map((file) => readFileSync(join(players[name], file))).map((data) => [
  data.length, gzipSync(data, { level: 9 }).length, brotliCompressSync(data, { params: { [constants.BROTLI_PARAM_SIZE_HINT]: data.length } }).length]);
const weights = { before: weigh('before'), now: weigh('now') }, sum = (name, at) => weights[name].reduce((all, one) => all + one[at], 0);
for (const [at, how] of [[0, 'as it is'], [1, 'with gzip'], [2, 'with Brotli']]) {
  const was = sum('before', at), is = sum('now', at);
  console.log(`Download ${how}: ${kB(was)} before, ${kB(is)} now, ${is < was ? '-' : '+'}${kB(Math.abs(is - was))}`);
}
for (const file of new Set([...first.before.files, ...first.now.files])) {
  const size = (name) => first[name].files.includes(file) ? readFileSync(join(players[name], file)).length : 0;
  if (size('now') !== size('before')) console.log(`  ${file}: ${size('before')} bytes before, ${size('now')} now`);
}
for (const file of more(first.now.files, first.before.files)) failed.push(`${file} is new in the download`);
for (const file of more(first.before.files, first.now.files)) failed.push(`${file} is no longer in the download`);

const things = new Set([...Object.keys(first.before.things), ...Object.keys(first.now.things)]);
let made = 0;
for (const thing of [...things].sort()) {
  const [was, is] = [first.before.things[thing] ?? [], first.now.things[thing] ?? []];
  made += is.length;
  if (was.length !== is.length) failed.push(`${is.length} instead of ${was.length} ${thing}: ${is.join(', ') || 'none'}`);
}
console.log(`${made} buffers and textures up to the first picture. ${first.before.modules} shader modules with ${first.before.letters} characters before, ${first.now.modules} with ${first.now.letters} now`);

// In turns, and every second time the other way round.
const turns = (i) => i % 2 ? ['now', 'before'] : ['before', 'now'], middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
if (starts) {
  const all = { before: [], now: [] };
  for (let i = 0; i < starts; ++i) for (const name of turns(i)) all[name].push(await start(players[name], seed++));
  for (const [what, key] of [['First picture', 'shown'], ['Longest pipeline', 'longest']]) {
    const [was, is] = ['before', 'now'].map((name) => all[name].map((one) => one[key])), apart = is.map((ms, i) => ms - was[i]).sort((a, b) => a - b);
    console.log(`${what} of ${starts} cold starts: ${middle(was).toFixed(0)} ms before, ${middle(is).toFixed(0)} now. A pair differs by ${middle(apart).toFixed(0)} (${apart[0].toFixed(0)} to ${apart.at(-1).toFixed(0)})`);
  }
}
if (runs) {
  const all = { before: [], now: [] };
  for (let i = 0; i < runs; ++i) for (const name of turns(i)) {
    const result = await runWebMeasure({ player: players[name], frames: frames + WARM_FRAMES, seconds: 1 / 60, warm: WARM_FRAMES, width, height, quality: 'high', timeoutMs: 180_000, browserInfo: { module: { chromium } } });
    assert.ok(result.ok, `${name}: ${JSON.stringify(result.problems)}`);
    all[name].push(readRun(result.recording));
  }
  const { verdict, metrics, parts } = compareRuns(all.before, all.now);
  console.log(`Frames of ${width} x ${height}, ${runs} runs of ${frames} each: ${verdict}`);
  for (const m of metrics) console.log(`  ${m.name}: ${m.beforeMs} ms before, ${m.nowMs} now, ${m.changePercent}% (${m.fromPercent}% to ${m.toPercent}%), ${m.verdict}`);
  for (const p of parts) console.log(`  ${p.name}: ${p.differenceMs > 0 ? 'more' : 'less'} in every pair`);
  for (const part of Object.keys(all.now[0].parts).filter((part) => part.startsWith('gpu'))) {
    const [was, is] = ['before', 'now'].map((name) => middle(all[name].map((run) => run.parts[part] ?? 0)));
    if (Math.max(was, is) >= .1) console.log(`  ${part}: ${was.toFixed(3)} ms before, ${is.toFixed(3)} now`);
  }
}
for (const line of failed) console.log(`DIFFERS  ${line}`);
assert.equal(failed.length, 0, 'The game loads or makes something that it did not need before');
console.log('same-start: passed');
