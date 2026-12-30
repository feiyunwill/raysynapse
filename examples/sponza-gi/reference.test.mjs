// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { PNG } from 'pngjs';
import { compareReference } from './reference.mjs';

function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'sponza-reference-'));
  t.after(() => rmSync(dir, { recursive: true }));
  const captures = ['off', 'probes', 'contact'].map(name => ({
    sampling: 'supersampled', sceneWidth: 64, sceneHeight: 48, diffuseLimited: false,
    file: name + '.png', diffuseLight: name === 'off' ? 'off' : 'hardwareProbes', occlusionTraced: name === 'contact',
  }));
  function save() {
    writeFileSync(join(dir, 'report.json'), JSON.stringify({ width: 64, height: 48, captures }));
  }
  save();
  function write(name, delta = 0, shift = 0, width = 64, alpha = 255) {
    const png = new PNG({ width, height: 48 });
    for (let y = 0; y < png.height; y++) {
      for (let x = 0; x < width; x++) {
        const c = 30 + ((x - shift + 64) * (y + 3) % 17) * 2 + (x - shift > y ? 64 : 0);
        png.data.set([c + delta, c, c, alpha], 4 * (y * width + x));
      }
    }
    const file = join(dir, name + '.png');
    writeFileSync(file, PNG.sync.write(png));
    return file;
  }
  const args = [dir, write('peer', 6), write('half', 3), write('final'), write('repeat')];
  for (const name of ['off', 'probes', 'contact']) write(name, -9);
  return { args, compare: () => compareReference(...args), write, save, captures };
}

test('Reports signed and absolute per-channel codes, nearest rank P95 and file digests', t => {
  const report = fixture(t).compare();
  assert.deepEqual(report.issues, []);
  assert.deepEqual(report.rgb8.half, { meanAbsolute: 1, p95: 3, signedMean: 1 });
  assert.deepEqual(report.rgb8.contact, { meanAbsolute: 3, p95: 9, signedMean: -3 });
  assert.equal(report.rgb8.peer.meanAbsolute, 2);
  assert.match(report.sha256.contact, /^[a-f0-9]{64}$/);
  assert.equal(report.byReferenceLuma.some(b => b.max === 8), false);
  assert.equal(report.byReferenceLuma.reduce((sum, b) => sum + b.pixels, 0), 64 * 48);
  assert.ok(report.byReferenceLuma.every(b => b.contact.meanAbsolute === 3));
  assert.ok(report.byReferenceLuma.every(b => b.contact.lumaBias === -1.9134));
});

test('Keeps the same reference bands when errors cross boundaries or cancel across the image', t => {
  const { args, compare } = fixture(t);
  for (const [file, codes] of [
    [args[3], [8, 9, 32, 33, 128, 129]], [args[4], [8, 9, 32, 33, 128, 129]],
    [args[1], [8, 9, 32, 33, 124, 125]],
    [join(args[0], 'contact.png'), [12, 13, 32, 33, 128, 129]],
  ]) {
    const png = new PNG({ width: 64, height: 48 });
    for (let i = 0; i < png.data.length; i += 4) {
      const code = codes[i / 4 % codes.length];
      png.data.set([code, code, code, 255], i);
    }
    writeFileSync(file, PNG.sync.write(png));
  }
  const { byReferenceLuma: bands, rgb8 } = compare();
  assert.equal(rgb8.contact.meanAbsolute, rgb8.peer.meanAbsolute);
  assert.deepEqual(bands.map(b => [b.max, b.pixels]), [[8, 512], [32, 1024], [128, 1024], [255, 512]]);
  assert.deepEqual(bands.map(b => b.contact.lumaBias), [4, 2, 0, 0]);
  assert.deepEqual(bands.map(b => b.peer.meanAbsolute), [0, 0, 2, 4]);
  assert.deepEqual(bands.map(b => b.contactGap), [2 / 3, 2 / 3, -2 / 3, -2 / 3]);
});

test('Rejects an accumulating reference and a displaced peer without correcting the images', t => {
  const { write, compare } = fixture(t);
  write('half', 4);
  write('repeat', 1);
  write('peer', 0, 3);
  const report = compare();
  assert.equal(report.issues.length, 3);
  assert.equal(report.offsets.peer.dx, 3);
  assert(report.rgb8.peer.meanAbsolute > 0);
});

test('Rejects an alias, an identical peer and unverified or mixed probe modes', t => {
  const { args, compare, write, captures, save } = fixture(t);
  const peer = args[1];
  args[1] = args[3];
  assert.throws(compare, /same file/);
  args[1] = peer;
  write('peer');
  assert.match(compare().issues[0], /identical/);
  captures[2].sceneWidth = 32;
  save();
  assert.throws(compare, /contact/);
  captures[2].sceneWidth = 64;
  for (const mode of [undefined, 'unknown', 'probes']) {
    captures[2].diffuseLight = mode;
    save();
    assert.throws(compare, /contact/);
  }
});

test('Refuses a moving history, missing contact, resampled extent or transparent reference', t => {
  const { write, compare, save, captures } = fixture(t);
  write('final', 0, 0, 64, 0);
  assert.throws(compare, /transparency/);
  write('final', 0, 0, 63);
  assert.throws(compare, /64 × 48/);
  write('final');
  captures[2].route = [{}];
  save();
  assert.throws(compare, /stationary/);
  captures.pop();
  save();
  assert.throws(compare, /contact/);
});
