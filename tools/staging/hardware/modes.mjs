// SPDX-License-Identifier: MIT
// What each hardware mode has to show, read again from its log and its files. The control text is the reason
// for which a run with a deliberate mistake must fail.
import assert from 'node:assert/strict';
import { digest, gradeFrame, model } from './check-native.mjs';

const triangle = file => ({ [file]: data => gradeFrame(file, 127, 73, data) });
const pixels = (file, w, h) => ({ [file]: data => {
  assert.equal(data.length, w * h * 4, 'Bad packed byte count for ' + file);
  // The program compared every pixel. Its kernels repeat no colour before 64 columns and 64 rows.
  assert(new Set(new Uint32Array(Uint8Array.from(data).buffer)).size >= 4096, 'Uniform or incomplete picture in ' + file);
} });
const words = (file, wanted) => ({ [file]: data => {
  const actual = Array.from({ length: data.length / 4 }, (_, i) => data.readUInt32LE(4 * i));
  assert.deepEqual(actual, wanted, 'Wrong words in ' + file);
} });
const bumped = Array.from({ length: 64 }, (_, i) => ((i * i * 3 + i + 1) * 3 + i + 1) >>> 0);
const marked = Array.from({ length: 16 }, (_, i) => i < 5 ? 100 + i : 0);
const native = ['d3d12', 'vulkan'];

export const modes = {
  'rhi-compute': { files: words('compute.words', bumped), lines: [/^Two dispatches of 4 x 1 x 1 groups gave 64 exact words$/m],
    control: /^Word 0 is 1 and not 4$/m },
  'rhi-graphics-indirect': { files: triangle('indirect.rgba'), lines: [/^A dispatch wrote the arguments of the draw 127 x 73$/m],
    control: /^triangle unexpected pixel at / },
  'rhi-indirect-compute': { files: words('indirect-compute.words', marked), lines: [/^A dispatch wrote the count of 5 groups for the next one$/m],
    control: /^Group 4 left 0$/m },
  'rhi-queries': { files: triangle('queries.rgba'), adapters: 2,
    lines: [/^Two timestamps around the draw are \d+(\.\d+)?(e\+\d+)? ns apart$/m, /^Without a clock no query reached the device$/m],
    control: /^Expected two timestamps and one resolve$/m },
  'rhi-stale-foreign': { files: triangle('stale.rgba'),
    lines: [/^Slot \d+ generation \d+ refused: Expired resource generation$/m, /^Handle of another device refused: Foreign or inactive device resource$/m],
    control: /^Accepted an expired handle$/m },
  'rhi-unsupported': { files: {}, lines: [/^Storage for sRGB is absent and was refused: /m, /^Width \d+ refused: Invalid 2D target extent$/m, /^Stride 4096 refused: /m],
    control: /^Accepted an unsupported picture$/m },
  'rhi-presentation': { files: triangle('presentation.rgba'),
    lines: [/^Presented 127 x 73 with native result \d+$/m, /^Skipped one frame without a surface$/m, /^The picture after the gap is complete$/m],
    control: /^triangle unexpected pixel at / },
  'rhi-loss': { files: triangle('loss.rgba'), adapters: 2, lines: [/^Lost with work pending: \S.*$/m, /^A new device drew the triangle$/m],
    control: /^The device did not report its loss$/m },
  'rhi-completion': { files: triangle('completion.rgba'), lines: [/^Held for 100 polls without a release, then released [4-9] objects$/m],
    control: /^Completed while the queue was held$/m },

  'graph-match-explicit': { files: pixels('graph-focus.rgba', 307, 209), lines: [/^\d\d+ native commands and every pixel match the explicit order$/m],
    control: /^Commands differ at \d+: graph dispatch of 0 none>none 10,7,1, by hand dispatch of 0 none>none 9,7,1$/m },
  'graph-first-last': { files: {}, lines: [/^Picture 0 planned 0\.\.9 native 0\.\.9$/m, /^Picture 11 planned 7\.\.8 native 7\.\.8$/m],
    check: log => {
      const rows = [...log.matchAll(/^Picture (\d+) planned (\S+) native (\S+)$/gm)];
      assert.equal(rows.length, 12, 'Missing picture lifetimes');
      for (const [, picture, planned, seen] of rows) assert.equal(planned, seen, 'Lifetime of picture ' + picture);
    }, control: /^Lifetime of picture 7 differs$/m },
  'graph-peak': { files: pixels('graph-peak.rgba', 307, 209), lines: [],
    check: log => {
      const row = log.match(/^Planned peak (\d+) bytes, native (\d+) bytes in 3 allocations, separate pictures (\d+) bytes$/m);
      assert(row, 'Missing planned and native peak');
      assert.equal(row[1], row[2], 'Native allocations differ from the planned peak');
      assert.equal(row[1] * 5, row[3] * 3, 'No memory was reused');
    }, control: /^Native allocations differ from the planned peak$/m },
  'graph-barriers': { files: pixels('graph-barriers.rgba', 307, 209), lines: [/^\d+ edges have a native counterpart, (9|0) barriers start a transient picture$/m],
    check: (log, api) => {
      const rows = [...log.matchAll(/^Edge (\d+)>(\d+) picture (\d+) [a-z ]+ (\S+)>(\S+) \| (.+)$/gm)];
      assert(rows.length > 20, 'Missing plan edges');
      assert.equal(rows.length, Number(log.match(/^(\d+) edges have/m)?.[1]), 'Edges without a line');
      for (const [line, , to, , from, into, found] of rows) {
        const pair = found.match(/^(barrier|usage scope) (\S+)>(\S+) at (\d+)$/);
        assert(pair || /^(left to the next usage scope|one state for (all readers|a target))$/.test(found), 'Missing native barrier: ' + line);
        if (!pair) continue;
        assert.equal(pair[1], native.includes(api) ? 'barrier' : 'usage scope');
        assert(pair[2] === from && pair[3] === into && Number(pair[4]) <= Number(to), 'Wrong native barrier: ' + line);
      }
      assert(rows.filter(row => / at \d+$/.test(row[6])).length > rows.length / 2, 'Most edges need a native barrier of their own');
    }, control: /^No native barrier for edge 1>2 of picture 3$/m },
  'graph-no-write-rejected': { files: pixels('graph-rejected.rgba', 307, 209),
    lines: ['missing producer', 'cycle', 'wrong extent', 'replaced picture', 'shared memory in use'].map(what => new RegExp('^Without a native call, ' + what + ': \\S', 'm')),
    control: /^Accepted a rejected graph: missing producer$/m },
  'graph-resize': { files: { ...pixels('graph-resize-old.rgba', 127, 73), ...pixels('graph-resize-new.rgba', 201, 111) },
    lines: [/^Replaced 3 pictures of 127 x 73 with 201 x 111 while the old frame was pending$/m, /^Old batch refused: \S/m],
    control: /^The earlier submission was not pending$/m },
  'graph-aliasing': { files: { ...pixels('graph-alias-early.rgba', 154, 105), ...pixels('graph-alias-late.rgba', 154, 105) }, lines: [],
    check: (log, api) => assert.match(log, native.includes(api) ? /^\d+ planned alias edges, 1 native aliasing barrier in 1 allocation$/m
      : /^\d+ planned alias edges, WebGPU reuses 1 picture and does not alias memory$/m), control: /^The two pictures do not share one allocation$/m },
  'graph-attachment-scope': { files: { ...triangle('graph-scopes.rgba'), ...pixels('graph-scopes-copy.rgba', 127, 73) },
    lines: [/^Scope 1 picture 0 planned clear store, native clear store with 2 draws$/m, /^Scope 2 picture 0 planned load store, native load store with 1 draws$/m,
      /^Scope 3 picture 2 planned clear discard, native clear discard with 1 draws$/m], control: /^Expected 3 native scopes and got 4$/m },
  'graph-resources-in-flight': { files: { ...pixels('graph-flight-first.rgba', 127, 73), ...pixels('graph-flight-second.rgba', 154, 105) },
    lines: [/^Two frames pending, the first completion released 3 pictures of its own and none of the next$/m],
    control: /^The second frame completed with the first$/m },
};

export function selectModes(list) {
  const names = list === 'all' ? Object.keys(modes) : list.split(',');
  for (const name of names) assert(Object.hasOwn(modes, name), 'Unknown mode ' + name + '. Choose from ' + Object.keys(modes).join(', '));
  return names;
}

export function checkMode(name, api, log, identity, read) {
  const { files, lines, check, adapters = 1 } = modes[name];
  const text = log.replaceAll('\r', '');
  assert(text.startsWith('Hardware mode ' + name + '\n'), 'Another mode ran than ' + name);
  const found = text.split('\n').filter(line => line.startsWith('Hardware adapter '));
  assert(found.length >= adapters && found.every(line => line === 'Hardware adapter ' + identity), 'Unexpected or missing hardware adapter ' + found.join(', '));
  for (const line of lines) assert.match(text, line, name + ' is incomplete');
  check?.(text, api);
  const result = {};
  for (const [file, grade] of Object.entries(files)) {
    const data = read(file);
    assert(Buffer.isBuffer(data) && data.length, 'Missing ' + file);
    grade(data);
    result[file] = digest(data);
  }
  return result;
}

export function checkControl(name, reason) {
  const text = reason.replaceAll('\r', '').trim();
  assert.match(text, modes[name].control, name + ' failed for another reason than its deliberate mistake');
  return text;
}

// Integer kernels and one rasterizer rule leave a single correct file for all three APIs.
export function matchModes(results, name, frames, api) {
  results[name] ??= frames;
  assert.deepEqual(frames, results[name], name + ' on ' + api + ' differs from the other APIs');
}

export function testModes() {
  const log = 'Hardware mode rhi-compute\nHardware adapter ' + model + '\nTwo dispatches of 4 x 1 x 1 groups gave 64 exact words\n';
  const data = Buffer.from(new Uint32Array(bumped).buffer), read = () => data;
  const frames = checkMode('rhi-compute', 'd3d12', log, model, read);
  assert.throws(() => checkMode('rhi-queries', 'd3d12', log, model, read), /Another mode/);
  assert.throws(() => checkMode('rhi-compute', 'd3d12', log.replace(model, 'WARP'), model, read), /adapter/);
  assert.throws(() => checkMode('rhi-compute', 'd3d12', log.replace('Two', 'One'), model, read), /incomplete/);
  assert.throws(() => checkMode('rhi-compute', 'd3d12', log, model, () => undefined), /Missing compute/);
  const wrong = Buffer.from(data);
  wrong[0]++;
  assert.throws(() => checkMode('rhi-compute', 'd3d12', log, model, () => wrong), /Wrong words/);
  assert.throws(() => checkControl('rhi-compute', 'Create device failed'), /another reason/);
  checkControl('rhi-compute', 'Word 0 is 1 and not 4\r\n');
  const results = {};
  matchModes(results, 'rhi-compute', frames, 'd3d12');
  assert.throws(() => matchModes(results, 'rhi-compute', { 'compute.words': digest(wrong) }, 'vulkan'), /differs/);
  const edge = '3>4 picture 5 read after write storage>sampled | ';
  const edges = found => Array.from({ length: 21 }, () => 'Edge ' + edge + found).join('\n') + '\n21 edges have a native counterpart, 9 barriers start a transient picture\n';
  const { check } = modes['graph-barriers'];
  check(edges('barrier storage>sampled at 4'), 'vulkan');
  for (const found of ['missing', 'barrier storage>sampled at 5', 'barrier color>sampled at 4', 'usage scope storage>sampled at 4', 'one state for all readers'])
    assert.throws(() => check(edges(found), 'vulkan'), /barrier|usage scope/);
  assert.throws(() => modes['graph-peak'].check('Planned peak 3 bytes, native 5 bytes in 3 allocations, separate pictures 5 bytes'), /differ/);
  assert.throws(() => modes['graph-aliasing'].check('4 planned alias edges, 1 native aliasing barrier in 1 allocation', 'webgpu'));
  assert.throws(() => modes['graph-first-last'].check('Picture 0 planned 0..9 native 0..8'), /Missing/);
  assert.deepEqual(selectModes('all').length, 18);
  assert.throws(() => selectModes('none'), /Unknown mode/);
}
