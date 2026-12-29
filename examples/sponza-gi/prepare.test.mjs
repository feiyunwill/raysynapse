import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { getBounds, NodeIO } from '@gltf-transform/core';
import { PNG } from 'pngjs';
import { routeFile, timingSummary } from './timing.mjs';

const script = fileURLToPath(new URL('./prepare.mjs', import.meta.url));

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
