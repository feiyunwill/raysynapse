// SPDX-License-Identifier: MIT
// node --test tools/focus-bindings.test.mjs. No GPU, graphics SDK or downloads.
// Check the slots the compiler emits. A driver run must still verify the bound views.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import test from 'node:test';

const root = resolve(import.meta.dirname, '..');
const local = join(root, 'out/tools/slang-2026.24/bin', process.platform === 'win32' ? 'slangc.exe' : 'slangc');
const compiler = process.env.SLANGC || (existsSync(local) ? local : 'slangc');
const missing = [compiler, 'cmake', 'ninja'].find(tool =>
  spawnSync(tool, [tool === compiler ? '-version' : '--version']).error?.code === 'ENOENT');

function cmake(...args) {
  const result = spawnSync('cmake', args, { cwd: root, encoding: 'utf8', timeout: 60000 });
  assert.ifError(result.error);
  assert.equal(result.status, 0, `cmake ${args.join(' ')}\n${result.stdout}${result.stderr}`);
}

// DXC's DxilPipelineStateValidation.h. The PSV0 part stores the byte sizes of
// the runtime info and each resource record. These kernels use single registers.
function dxil(data) {
  const word = at => data.readUInt32LE(at);
  assert.equal(data.toString('ascii', 0, 4), 'DXBC');
  for (let i = 0; i < word(28); i++) {
    const part = word(32 + 4 * i);
    if (data.toString('ascii', part, part + 4) !== 'PSV0') continue;
    const info = part + 8, table = info + 4 + word(info);
    const count = word(table), stride = word(table + 4);
    assert.ok(stride >= 16 && table + 8 + count * stride <= info + word(part + 4));
    const slots = [];
    for (let j = 0; j < count; j++) {
      const row = table + 8 + j * stride;
      const type = { 2: 'b', 3: 't', 6: 'u' }[word(row)]; // CBV, typed SRV, typed UAV
      assert.ok(type, 'Unexpected focus resource type');
      assert.equal(word(row + 4), 0, 'Expected register space 0');
      assert.equal(word(row + 8), word(row + 12), 'Unexpected register range');
      slots.push(type + word(row + 8));
    }
    return slots;
  }
  assert.fail('No DXIL pipeline validation data');
}

function spirv(data) {
  const word = i => data.readUInt32LE(i * 4);
  assert.equal(word(0), 0x07230203);
  const sets = new Map(), bindings = new Map();
  for (let i = 5; i < data.length / 4;) {
    const count = word(i) >>> 16, op = word(i) & 0xffff;
    assert.ok(count && i + count <= data.length / 4, `Invalid SPIR-V instruction at word ${i}`);
    if (op === 71 && count === 4) { // OpDecorate
      if (word(i + 2) === 33) bindings.set(word(i + 1), word(i + 3));
      if (word(i + 2) === 34) sets.set(word(i + 1), word(i + 3));
    }
    i += count;
  }
  return [...bindings].map(([id, slot]) => `${sets.get(id)}:${slot}`);
}

function wgsl(data) {
  const slots = [];
  for (const [attrs] of data.toString().matchAll(/(?:@(?:binding|group)\(\d+\)\s*){2}/g)) {
    const group = /@group\((\d+)\)/.exec(attrs);
    const binding = /@binding\((\d+)\)/.exec(attrs);
    assert.ok(group && binding, `Invalid WGSL resource attributes ${attrs}`);
    slots.push(`${group[1]}:${binding[1]}`);
  }
  return slots;
}

for (const [backend, extension, inspect] of [
  ['D3D12', 'dxil', dxil], ['Vulkan', 'spv', spirv], ['WebGPU', 'wgsl', wgsl],
]) {
  const direct = backend === 'D3D12';
  const skip = missing ? `Missing ${missing}. Provide CMake, Ninja and Slang (SLANGC or PATH).`
    : direct && process.platform !== 'win32' ? 'Run the DXIL check on Windows with DXC' : false;
  test(`ARC-06 ${backend} focus slot check rejects a staged kernel missing its shares output`, { skip }, () => {
    const out = join(root, 'out');
    mkdirSync(out, { recursive: true });
    const dir = mkdtempSync(join(out, 'focus-bindings-'));
    cmake('-S', 'tools/staging/focus', '-B', dir, '-G', 'Ninja', `-DENGINE_NODE=${process.execPath}`,
      ...(compiler === 'slangc' ? [] : [`-DSLANGC=${resolve(compiler)}`]));
    cmake('--build', dir, '--target', backend, '--parallel', '1');

    const staged = join(dir, `focus-half.${extension}`);
    const slots = name => {
      copyFileSync(join(dir, 'shaders', `focus-${name}.${extension}`), staged);
      return inspect(readFileSync(staged)).sort();
    };
    const shares = direct ? 'u1' : '0:7';
    const checkHalf = actual => {
      assert.ok(actual.includes(shares), `ARC-06 ${staged} missing shares binding ${shares}. Stage focus-half.`);
      assert.deepEqual(actual, direct ? ['b0', 't0', 't1', 'u0', 'u1'] : ['0:0', '0:1', '0:2', '0:6', '0:7'],
        `ARC-06 ${staged} must bind the focus frame, picture, depth, colour and shares.`);
    };
    checkHalf(slots('half'));
    // A valid reduction kernel has one output. Stage it under the wrong name.
    const wrong = slots('level');
    assert.deepEqual(wrong, direct ? ['t0', 'u0'] : ['0:1', '0:6'], `ARC-06 ${backend} focus-level bindings`);
    assert.throws(() => checkHalf(wrong), /missing shares binding/);
    checkHalf(slots('half'));
    rmSync(dir, { recursive: true });
  });
}
