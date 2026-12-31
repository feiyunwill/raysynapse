// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { checkControl, checkMode, matchModes, selectModes, testModes } from './modes.mjs';

export const cases = [
  ['odd.rgba', 127, 73], ['clear.rgba', 127, 73], ['even.rgba', 64, 64], ['repeat.rgba', 127, 73],
];
export const model = 'NVIDIA GeForce RTX 4090';
export const digest = bytes => createHash('sha256').update(bytes).digest('hex');
export const save = (dir, name, data) => writeFileSync(join(dir, name), data, { flag: 'wx' });
export const json = (dir, name, data) => save(dir, name, JSON.stringify(data, null, 2) + '\n');

export function fresh(path) {
  const dir = resolve(path);
  mkdirSync(dirname(dir), { recursive: true });
  assert(!existsSync(dir), 'Choose a new output directory to preserve ' + dir);
  mkdirSync(dir);
  return dir;
}

export function checkLog(log, faults, identity = model) {
  const lines = log.trim().split(/\r?\n/);
  const adapters = lines.filter(line => line.startsWith('Hardware adapter '));
  assert(adapters.length && adapters.every(line => line === 'Hardware adapter ' + identity),
    'Unexpected or missing hardware adapter in fixture output ' + adapters.join(', '));
  assert.deepEqual(lines.filter(line => line.includes('.rgba checked ')),
    cases.map(([name, w, h]) => name + ' checked ' + w + ' x ' + h), 'Missing or unexpected frame confirmation');
  assert.equal(lines.filter(line => line === 'Injected failures recovered').length, faults ? 1 : 0,
    'Wrong fault mode or missing recovery confirmation');
}

// Screen-space area ratios at pixel centres. The apex is at (w/2, h/8)
// and the horizontal base runs from w/8 to 7w/8 at y = 7h/8.
function weights(x, y, w, h) {
  const g = (7 * h - 8 * y - 4) / (6 * h);
  const offset = (2 * x + 1 - w) / (1.5 * w);
  return [(1 - g) / 2 - offset, g, (1 - g) / 2 + offset];
}

export function gradeFrame(file, w, h, data, draw = true) {
  assert(Buffer.isBuffer(data), 'Missing ' + file);
  assert.equal(data.length, w * h * 4, 'Bad packed byte count for ' + file);
  for (let y = 0; y < h; ++y) for (let x = 0; x < w; ++x) {
    const start = 4 * (y * w + x);
    const alpha = data[start + 3];
    const at = file + ' (' + x + ', ' + y + ')';
    // Poison codes 0x5a and 0xcd are valid colours, never valid alpha.
    assert(alpha === 64 || alpha === 192, at + ' invalid alpha or uninitialised readback');
    const rgb = weights(x, y, w, h);
    const edge = Math.min(...rgb);
    if (draw && Math.abs(edge) < 0.0002) continue;
    const inside = draw && edge > 0;
    const expected = inside ? [...rgb.map(c => Math.round(255 * c)), 192] : [8, 16, 32, 64];
    for (let c = 0; c < 4; ++c) {
      const value = data[start + c];
      if (Math.abs(value - expected[c]) > (inside && c < 3 ? 1 : 0))
        throw new Error(at + ' channel ' + c + ' got ' + value + ', expected ' + expected[c]);
    }
  }
  return digest(data);
}

export function grade(frames) {
  const hashes = Object.fromEntries(cases.map(([file, w, h]) => [file, gradeFrame(file, w, h, frames[file], file !== 'clear.rgba')]));
  assert(frames['odd.rgba'].equals(frames['repeat.rgba']), 'Repeat image changed');
  return hashes;
}

export function compare(control, frames, name) {
  for (const [file, w, h] of cases) {
    let count = 0, ties = 0, first;
    for (let i = 0; i < control[file].length; ++i) {
      if (control[file][i] === frames[file][i]) continue;
      const x = (i >> 2) % w, y = Math.floor(i / (4 * w));
      first ??= [x, y, i % 4].join(',');
      if (file !== 'clear.rgba' && Math.abs(Math.min(...weights(x, y, w, h))) < 0.0002) ++ties;
      ++count;
    }
    if (count) throw new Error(name + ' ' + file + ' differs by ' + count + ' bytes (' + ties +
      ' near tie edges), first x,y,channel ' + first);
  }
}

const extensions = { d3d12: 'dxil', vulkan: 'spv' };
const files = api => ['indexed.exe', ...['vs', 'ps'].map(stage => 'shaders/indexed-' + stage + '.' + extensions[api])];
const inputs = (dir, api) => Object.fromEntries(files(api).map(file => [file, digest(readFileSync(join(dir, file)))]));
const readFrames = dir => Object.fromEntries(cases.map(([file]) => [file, readFileSync(join(dir, file))]));

function checkApis(apis) {
  assert(apis.includes('d3d12') && apis.includes('vulkan'), 'Supply both D3D12 and Vulkan builds');
}

// Revalidate the actual files as well as the native success record before opening a browser.
export function nativeControl(root, faults) {
  const { lanes, injected } = JSON.parse(readFileSync(join(root, 'report.json'), 'utf8'));
  assert.equal(injected, faults, 'Match --faults to the native control');
  checkApis(lanes.map(lane => lane.api));
  let control;
  for (const [index, lane] of lanes.entries()) {
    assert(Object.hasOwn(extensions, lane.api), 'Invalid native API');
    const dir = join(root, index + '-' + lane.api);
    checkLog(readFileSync(join(dir, 'stdout.log'), 'utf8'), faults);
    assert.deepEqual(inputs(dir, lane.api), lane.inputs, 'Native program changed in ' + dir);
    const frames = readFrames(dir);
    assert.deepEqual(grade(frames), lane.frames, 'Native capture changed in ' + dir);
    control ??= frames;
    compare(control, frames, dir);
  }
  return control;
}

function identify(builds) {
  const jobs = builds.map(build => {
    const apis = Object.keys(extensions).filter(api => files(api).every(file => existsSync(join(build, file))));
    assert.equal(apis.length, 1, 'Expected indexed.exe and one complete shader pair in ' + build);
    return { build, api: apis[0] };
  });
  checkApis(jobs.map(job => job.api));
  return jobs;
}

// Every mode runs twice in directories of its own, once with its deliberate mistake.
function launchModes(builds, out, names) {
  const jobs = identify(builds);
  const root = fresh(out), results = {};
  const execute = (build, name, dir, control) => {
    mkdirSync(dir, { recursive: true });
    copyFileSync(join(build, 'indexed.exe'), join(dir, 'indexed.exe'));
    cpSync(join(build, 'shaders'), join(dir, 'shaders'), { recursive: true });
    const run = spawnSync(join(dir, 'indexed.exe'), control ? [name, 'control'] : [name],
      { cwd: dir, timeout: 45_000, killSignal: 'SIGKILL', encoding: 'utf8', windowsHide: true });
    save(dir, 'stdout.log', run.stdout ?? '');
    save(dir, 'stderr.log', run.stderr ?? '');
    rmSync(join(dir, 'shaders'), { recursive: true });
    rmSync(join(dir, 'indexed.exe'));
    if (run.error) throw run.error;
    return run;
  };
  for (const { build, api } of jobs) for (const name of names) {
    const dir = join(root, api, name);
    const run = execute(build, name, dir, false);
    assert.equal(run.status, 0, api + ' ' + name + ' failed ' + (run.signal ?? run.status) + '\n' + run.stdout + run.stderr);
    const frames = checkMode(name, api, run.stdout, model, file => readFileSync(join(dir, file)));
    const wrong = execute(build, name, dir + '-control', true);
    assert.notEqual(wrong.status, 0, api + ' ' + name + ' accepted its deliberate mistake');
    const refusal = checkControl(name, wrong.stderr);
    matchModes(results, name, frames, api);
    process.stdout.write(run.stdout);
    console.log('Passed ' + name + ' on ' + api + ' ' + model, frames);
    console.log('Refused the mistake in ' + name + ' on ' + api + ': ' + refusal);
  }
  json(root, 'modes.json', { adapter: model, apis: jobs.map(job => job.api), modes: results });
}

function launch(builds, out, faults) {
  const jobs = identify(builds);
  const root = fresh(out);
  const lanes = [];
  let control;
  for (const [index, { build, api }] of jobs.entries()) {
    const dir = join(root, index + '-' + api);
    mkdirSync(join(dir, 'shaders'), { recursive: true });
    for (const file of files(api)) copyFileSync(join(build, file), join(dir, file));
    const programs = inputs(dir, api);
    const run = spawnSync(join(dir, 'indexed.exe'), [], {
      cwd: dir, timeout: 45_000, killSignal: 'SIGKILL', encoding: 'utf8', windowsHide: true,
    });
    save(dir, 'stdout.log', run.stdout ?? '');
    save(dir, 'stderr.log', run.stderr ?? '');
    if (run.error) throw run.error;
    assert.equal(run.status, 0, dir + ' failed ' + (run.signal ?? run.status) + '\n' + run.stderr);
    checkLog(run.stdout, faults);
    const frames = readFrames(dir);
    const hashes = grade(frames);
    control ??= frames;
    compare(control, frames, dir);
    lanes.push({ api, adapter: model, inputs: programs, frames: hashes });
    console.log(api, model, hashes);
  }
  json(root, 'report.json', { injected: faults, lanes });
  console.log('Native captures match in ' + root);
}

export function selfTest() {
  const frames = {};
  for (const [file, w, h] of cases) {
    const data = frames[file] = Buffer.alloc(w * h * 4);
    for (let y = 0; y < h; ++y) for (let x = 0; x < w; ++x) {
      const nx = (2 * x + 1) / w - 1, ny = 1 - (2 * y + 1) / h;
      const green = (ny + 0.75) / 1.5, blue = (1 - green + nx / 0.75) / 2;
      const rgb = [1 - green - blue, green, blue];
      data.set(file !== 'clear.rgba' && Math.min(...rgb) > 0
        ? [...rgb.map(c => Math.round(c * 255)), 192] : [8, 16, 32, 64], 4 * (y * w + x));
    }
  }
  grade(frames);
  const stdout = ['Hardware adapter ' + model, ...cases.map(([file, w, h]) =>
    file + ' checked ' + w + ' x ' + h)].join('\n');
  checkLog(stdout, false);
  checkLog(stdout + '\nInjected failures recovered', true);
  assert.throws(() => checkLog(stdout, true), /fault mode/);
  assert.throws(() => checkLog(stdout.replace(model, 'WARP'), false), /adapter/);
  assert.throws(() => checkLog(stdout.split('\n').slice(0, -1).join('\n'), false), /confirmation/);
  assert.throws(() => checkApis(['vulkan', 'vulkan']), /D3D12/);
  assert.throws(() => grade({ ...frames, 'even.rgba': undefined }), /Missing even/);
  assert.throws(() => grade({ ...frames, 'even.rgba': frames['even.rgba'].subarray(4) }), /byte count/);
  for (const poison of [0xcd, 0x5a])
    assert.throws(() => grade({ ...frames, 'odd.rgba': Buffer.alloc(127 * 73 * 4, poison) }), /alpha/);
  assert.throws(() => grade({ ...frames, 'clear.rgba': frames['odd.rgba'] }), /channel/);
  assert.throws(() => grade({ ...frames, 'odd.rgba': frames['clear.rgba'] }), /channel/);
  const repeat = Buffer.from(frames['repeat.rgba']);
  const centre = 4 * (127 * 36 + 63);
  repeat[centre]++;
  const changed = { ...frames, 'repeat.rgba': repeat };
  assert.throws(() => grade(changed), /Repeat image/);
  assert.throws(() => compare(frames, changed, 'driver'), /differs/);
  repeat[centre]++;
  assert.throws(() => grade(changed), /channel/);
  testModes();
  console.log('Passed synthetic hardware, frame, interpolation, poison, fault and repeat checks.');
}

const usage = 'node check-native.mjs --out <new-directory> [--faults] <d3d12-build> <vulkan-build> [more-builds...]\n' +
  'node check-native.mjs --modes <all|name,name...> --out <new-directory> <d3d12-build> <vulkan-build>\n' +
  'node check-native.mjs --self-test\nRequires indexed.exe and its shaders directory in each build.';
if (import.meta.main) {
  try {
    const { values, positionals } = parseArgs({ allowPositionals: true, options: {
      out: { type: 'string' }, help: { type: 'boolean' }, 'self-test': { type: 'boolean' },
      faults: { type: 'boolean', default: false }, modes: { type: 'string' },
    } });
    if (values.help) console.log(usage);
    else if (values['self-test']) selfTest();
    else {
      assert(values.out && positionals.length >= 2, usage);
      if (values.modes) launchModes(positionals, values.out, selectModes(values.modes));
      else launch(positionals, values.out, values.faults);
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
