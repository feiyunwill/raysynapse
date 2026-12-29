// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { crc32, inflateRawSync } from 'node:zlib';
import { writeArchive, zip } from './package.mjs';

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'starter-archive-')), folder = join(root, 'player');
  t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 5 }));
  mkdirSync(folder);
  return { folder, file: join(root, 'player.zip') };
}

// Walk the local records and central directory independently. Each must end exactly
// where the next section starts, even if a compression attempt fell back to storage.
function check(t, top, entries) {
  const { file, folder } = fixture(t);
  for (const [name, data] of entries) {
    const path = join(folder, name);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, data);
  }
  writeArchive(file, folder, top);
  const bytes = readFileSync(file), end = bytes.length - 22;
  const u16 = at => bytes.readUInt16LE(at), u32 = at => bytes.readUInt32LE(at);
  assert.equal(u32(end), 0x06054b50);
  assert.equal(u16(end + 8), entries.length);
  assert.equal(u16(end + 10), entries.length);
  const directory = u32(end + 16);
  assert.equal(directory + u32(end + 12), end);
  let local = 0, central = directory;
  const sorted = entries.toSorted(([a], [b]) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
  for (const [name, data, method] of sorted) {
    const path = Buffer.from(top ? `${top}/${name}` : name);
    assert.equal(u32(central), 0x02014b50);
    assert.equal(u32(central + 42), local, name);
    assert.equal(u32(local), 0x04034b50);
    assert.equal(u16(central + 8) & 0x800, 0x800, name);
    assert.equal(u16(central + 10), method, name);
    assert.equal(u32(central + 16), crc32(data), name);
    assert.equal(u32(central + 24), data.length, name);
    assert.equal(u16(central + 28), path.length);
    assert.deepEqual(bytes.subarray(central + 46, central + 46 + path.length), path);
    // Both headers must agree on flags, method, time, CRC, sizes and name length.
    assert.deepEqual(bytes.subarray(local + 6, local + 28), bytes.subarray(central + 8, central + 30), name);
    assert.deepEqual(bytes.subarray(local + 30, local + 30 + path.length), path);
    const start = local + 30 + path.length + u16(local + 28);
    local = start + u32(central + 20);
    const payload = bytes.subarray(start, local);
    if (method === 8) {
      const { buffer, engine } = inflateRawSync(payload, { info: true });
      assert.equal(engine.bytesWritten, payload.length, name);
      assert(buffer.equals(data), name);
    } else assert(payload.equals(data), name);
    central += 46 + path.length + u16(central + 30) + u16(central + 32);
  }
  assert.equal(local, directory);
  assert.equal(central, end);
}

test('Windows archive preserves mixed and incompressible chunks and exact block boundaries', t => {
  const block = 1024 * 1024, noise = Buffer.alloc(2 * block);
  // A fixed xorshift sequence keeps the stored entry repeatable.
  let x = 1;
  for (let i = 0; i < noise.length; ++i) {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    noise[i] = x & 255;
  }
  const mixed = Buffer.alloc(2 * block + 17, 0x63);
  noise.copy(mixed, block, 0, block);
  for (const boundary of [block, 2 * block]) mixed.write('across', boundary - 3);
  check(t, 'Sample', [
    ['content/音.bin', mixed, 8],
    ['empty', Buffer.alloc(0), 0],
    ['content/a.bin', noise, 0],
    ['content/b.bin', Buffer.alloc(2 * block, 0x42), 8],
    ['Sample.exe', Buffer.alloc(block, 0x41), 8],
  ]);
});

test('web archive keeps index.html at the root and two files with the same leaf name', t => {
  check(t, '', [['index.html', Buffer.from('hello '.repeat(64)), 8], ['help/index.html', Buffer.from('a'), 0]]);
});

test('empty folder produces an empty directory', t => check(t, '', []));

test('the first reserved entry count has a ZIP64 end record and locator', () => {
  const empty = Buffer.alloc(0);
  const bytes = zip(Array.from({ length: 0xffff }, (_, i) => ({ name: String(i), data: empty })));
  const locator = bytes.length - 22 - 20;
  assert.equal(bytes.readUInt32LE(locator), 0x07064b50);
  const end = Number(bytes.readBigUInt64LE(locator + 8));
  assert.equal(end + 56, locator);
  assert.equal(bytes.readUInt32LE(end), 0x06064b50);
  assert.equal(bytes.readBigUInt64LE(end + 32), 0xffffn);
  assert.equal(bytes.readBigUInt64LE(end + 40) + bytes.readBigUInt64LE(end + 48), BigInt(end));
});

test('an existing archive survives an attempted write', t => {
  const { file, folder } = fixture(t);
  writeFileSync(file, 'previous');
  assert.throws(() => writeArchive(file, folder, ''));
  assert.equal(readFileSync(file, 'utf8'), 'previous');
});
