import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { getBounds, NodeIO } from '@gltf-transform/core';
import { PNG } from 'pngjs';
import { compareRelight } from './check.mjs';
import {
  captureSettings, routeComparisons, routeEnergy, routeFile, timingSummary, validateRelight, validateRelightPair,
} from './timing.mjs';

const script = fileURLToPath(new URL('./prepare.mjs', import.meta.url));

function walk(relightEnergy) {
  const report = { width: 2, height: 1, scene: { draws: 20 }, energy: 42, taa: true, routeHz: 30, timings: 0 };
  if (relightEnergy !== undefined) report.relightEnergy = relightEnergy;
  const ticks = [0, 160, 161, 192, 193, 194, 197, 224, 225, 258, 353];
  report.captures = ['off.png', 'probes.png', 'contact.png'].map(file => ({
    file, trackedBytes: 120,
    route: ticks.map(tick => ({
      tick, file: routeFile(file, tick, 353), energy: routeEnergy(report, tick),
      historyFrames: tick === 225 ? 0 : Math.max(0, tick >= 193 ? tick - 193 : tick - 161),
      sceneWidth: 2, sceneHeight: 1, cut: tick === 225,
    })),
  }));
  return report;
}

test('Sponza restores optional sun energy through the cut and turn without comparing unlike lighting', () => {
  for (const energy of [undefined, 0.001, 42, 10000]) {
    const report = walk(energy);
    validateRelight(report);
    assert.deepEqual(report.captures[0].route.map(f => f.energy),
      [42, 42, 0, 0, ...Array(7).fill(energy ?? 42)]);
    for (const [reference, ...ticks] of routeComparisons(report))
      for (const tick of ticks) assert.equal(routeEnergy(report, tick), routeEnergy(report, reference));
  }
  for (const value of [0, -1, 10001, Infinity, NaN, null, '1'])
    assert.throws(() => validateRelight(walk(value)), /Invalid relightEnergy/);
  assert.throws(() => validateRelight({ relightEnergy: 1 }), /requires a walk/);
});

test('Sponza relight controls exclude only the requested energy change and performance counters', () => {
  const trial = walk(0.5), baseline = walk();
  baseline.captures[1].trackedBytes++;
  validateRelightPair(trial, baseline);
  assert.notDeepEqual(captureSettings(trial), captureSettings(baseline));
  assert.equal(trial.captures[0].route.at(-1).energy, 0.5);
  for (const invalid of [walk(), walk(42), walk(43), { ...trial, lastOnly: true }, { ...trial, taa: false }])
    assert.throws(() => validateRelightPair(invalid, baseline));
  assert.throws(() => validateRelightPair(trial, walk(42)), /ordinary baseline/);
  const noReset = [walk(0.5), walk()];
  for (const run of noReset) run.captures[1].route.find(frame => frame.tick === 193).historyFrames = 32;
  assert.throws(() => validateRelightPair(...noReset), /history reset at tick 193/);
  assert.throws(() => validateRelightPair(trial, { ...baseline, scene: { draws: 21 } }), /Mismatched/);
  for (const field of ['historyFrames', 'sceneWidth', 'sceneHeight', 'cut', 'energy']) {
    const bad = structuredClone(baseline);
    bad.captures[1].route.at(-1)[field] = 9;
    assert.throws(() => validateRelightPair(trial, bad), /Mismatched|Unexpected energy/);
  }
  trial.captures[1].route[3].energy = 0.5;
  assert.throws(() => validateRelightPair(trial, baseline), /tick 192/);
});

test('Sponza relight checks decoded RGBA through darkness and requires a real RGB effect per mode', t => {
  const dir = mkdtempSync(join(tmpdir(), 'sponza-relight-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const other = join(dir, 'reference');
  mkdirSync(other);
  const trial = walk(0.5), control = walk();
  writeFileSync(join(other, 'CREDITS.md'), 'Sponza Addon Package Crew');
  writeFileSync(join(other, 'report.json'), JSON.stringify(control));
  const png = (red, alpha = 255) => PNG.sync.write({
    width: 2, height: 1, data: Buffer.from([red, 3, 5, alpha, 20, 10, 0, 255]),
  });
  const original = png(30), dimmed = png(12), alphaOnly = png(30, 200);
  for (const shot of trial.captures) {
    for (const { file, tick } of [shot, ...shot.route]) {
      writeFileSync(join(other, file), original);
      writeFileSync(join(dir, file), tick >= 193 ? dimmed : original);
    }
  }
  const result = compareRelight(dir, trial, other);
  assert.equal(result.identicalThrough192, 15);
  assert.equal(result.afterSwitch, 21);
  assert.equal(result.changedAfterSwitch, 21);
  for (const mode of Object.values(result.modes)) {
    assert.deepEqual(Object.keys(mode.differences), ['193', '194', '197', '224']);
    assert.deepEqual(mode.differences[193], { changedPixels: 1, overEightPixels: 1, meanAbsoluteRGB8: 3, peakRGB8: 18 });
  }
  for (const file of ['off.png', 'probes-192.png']) {
    writeFileSync(join(dir, file), alphaOnly);
    assert.throws(() => compareRelight(dir, trial, other), /differs before relighting/);
    writeFileSync(join(dir, file), original);
  }
  for (const frame of trial.captures[2].route)
    if (frame.tick >= 193) writeFileSync(join(dir, frame.file), alphaOnly);
  assert.throws(() => compareRelight(dir, trial, other), /contact.png did not change RGB/);
});

test('Sponza timed walks can keep just the final capture while sampling every tick', () => {
  const ticks = Array.from({ length: 354 }, (_, i) => i);
  assert.deepEqual(ticks.map(t => routeFile('contact.png', t, 353, true)).filter(Boolean), ['contact-353.png']);
  assert.equal(routeFile('off.png', 0, 353), 'off-000.png');
  assert.equal(routeFile('probes.png', 225, 353, false), 'probes-225.png');
  const routeGpuMs = ticks.map(t => ({ light: 1, total: t === 225 ? 9 : 2 }));
  const result = timingSummary({ serializedGpuMs: [routeGpuMs[0]], routeGpuMs });
  assert.equal(result.fullWalk.frames, 354);
  assert.equal(result.worstTick, 225);
  assert.equal(result.fullWalk.total.worst, 9);
});

test('Sponza timings separate the first draw from the walk and the warmed still', () => {
  const serializedGpuMs = [{ light: 1, total: 3 }, { light: 2, total: 5 }];
  const still = timingSummary({ serializedGpuMs });
  assert.deepEqual(Object.keys(still), ['still']);
  assert.equal(still.still.total.median, 4);
  const routeGpuMs = [{ light: 150, total: 154 }];
  for (let t = 100; t > 0; t--) routeGpuMs.push({ light: t, total: t + 5 });
  const result = timingSummary({ serializedGpuMs, routeGpuMs });
  assert.deepEqual(result.still, still.still);
  assert.deepEqual(result.firstDraw, { light: 150, total: 154 });
  assert.equal(result.remainingWalk.frames, 100);
  assert.deepEqual(result.remainingWalk.light, { mean: 50.5, median: 50.5, p95: 95, p99: 99, worst: 100 });
  assert.equal(result.remainingWalk.total.worst, 105);
  assert.equal(result.fullWalk.frames, 101);
  assert.equal(result.fullWalk.total.p95, 101);
  assert.equal(result.worstTick, 0);
  assert.equal(result.fullWalk.shade, undefined);
  assert.equal(routeGpuMs[1].light, 100);
});

test('Sponza walk retains nested shading times and the first worst tick', () => {
  const shot = { light: 1, total: 3, scene: 1.8, shade: 1.6, resolve: 0.2 };
  const report = {
    serializedGpuMs: [shot],
    routeGpuMs: [shot, { ...shot, total: 7 }, { ...shot, total: 7, shade: 1.7 }],
  };
  const result = timingSummary(report);
  assert.equal(result.still.resolve.worst, 0.2);
  assert.equal(result.fullWalk.shade.p95, 1.7);
  assert.equal(result.fullWalk.scene.median, 1.8);
  assert.equal(result.fullWalk.total.worst, 7);
  assert.equal(result.worstTick, 1);
  delete report.routeGpuMs[2].shade;
  assert.throws(() => timingSummary(report), /shade/);
  report.routeGpuMs[2].shade = -1;
  assert.throws(() => timingSummary(report), /shade/);
});

test('Sponza preparation keeps shared coordinates, colour and data maps without the exterior samples', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'sponza-gi-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const bin = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1]);
  writeFileSync(join(dir, 'part.bin'), Buffer.from(bin.buffer));
  const data = Buffer.alloc(512 * 4);
  for (let x = 0; x < 512; ++x) data.writeUInt32BE(x % 2 ? 0xffffffff : 0x000000ff, x * 4);
  const png = PNG.sync.write({ width: 512, height: 1, data });
  for (const name of ['diffuse.png', 'orm.png']) writeFileSync(join(dir, name), png);

  function part(name, x, uri = 'part.bin') {
    writeFileSync(join(dir, name), JSON.stringify({
      asset: { version: '2.0' },
      scenes: [{ nodes: [0, 1] }],
      nodes: [{ mesh: 0, translation: [x, 0, 0] }, { name: 'master_material', mesh: 0, translation: [50, 0, 0] }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
      buffers: [{ uri, byteLength: bin.byteLength }],
      bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
      ],
      images: [{ uri: './diffuse.png' }, { uri: 'orm.png' }],
      textures: [{ source: 0 }, { source: 1 }],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicRoughnessTexture: { index: 1 } } }],
    }));
  }

  part('base.gltf', -3);
  part('curtains.gltf', 2);
  const run = name => spawnSync(process.execPath, [script, 'base.gltf', 'curtains.gltf', name, '--max-size', '256'],
    { cwd: dir, encoding: 'utf8' });
  const result = run('joined.glb');
  assert.equal(result.status, 0, result.stderr);
  const io = new NodeIO();
  const bytes = readFileSync(join(dir, 'joined.glb'));
  const root = (await io.readBinary(bytes)).getRoot();
  assert.equal(root.listScenes().length, 1);
  assert.match(root.getAsset().copyright, /Intel Sample Library/);
  assert.deepEqual(getBounds(root.getDefaultScene()), { min: [-3, 0, 0], max: [3, 1, 0] });
  const material = root.listMaterials()[0];
  const color = PNG.sync.read(Buffer.from(material.getBaseColorTexture().getImage()));
  const orm = PNG.sync.read(Buffer.from(material.getMetallicRoughnessTexture().getImage()));
  assert.equal(color.width, 256);
  assert.equal(color.data[0], 188);
  assert.equal(orm.data[0], 128);

  assert.notEqual(run('joined.glb').status, 0);
  assert.deepEqual(readFileSync(join(dir, 'joined.glb')), bytes);
  part('base.gltf', 0, '%2e%2e/unexpected.bin');
  const escaped = run('bad.glb');
  assert.notEqual(escaped.status, 0);
  assert.match(escaped.stderr, /local resource/);
});
