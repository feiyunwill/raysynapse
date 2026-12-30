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
  const variables = new Map(), pointers = new Map(), images = new Map(), scalars = new Map();
  for (let i = 5; i < data.length / 4;) {
    const count = word(i) >>> 16, op = word(i) & 0xffff;
    assert.ok(count && i + count <= data.length / 4, `Invalid SPIR-V instruction at word ${i}`);
    if (op === 71 && count === 4) { // OpDecorate
      if (word(i + 2) === 33) bindings.set(word(i + 1), word(i + 3));
      if (word(i + 2) === 34) sets.set(word(i + 1), word(i + 3));
    }
    if (op === 59) variables.set(word(i + 2), word(i + 1)); // OpVariable
    if (op === 32) pointers.set(word(i + 1), word(i + 3)); // OpTypePointer
    if (op === 25) images.set(word(i + 1), i); // OpTypeImage
    if (op === 21 && word(i + 2) === 32 && !word(i + 3)) scalars.set(word(i + 1), 'u32');
    if (op === 22 && word(i + 2) === 32) scalars.set(word(i + 1), 'f32');
    i += count;
  }
  const slots = [], types = new Map();
  for (const [id, binding] of bindings) {
    const slot = `${sets.get(id)}:${binding}`;
    slots.push(slot);
    const at = images.get(pointers.get(variables.get(id)));
    if (at) types.set(slot, {
      scalar: scalars.get(word(at + 2)), dim: word(at + 3), ms: word(at + 6), sampled: word(at + 7),
      format: word(at + 8), formatOffset: 4 * (at + 8),
    });
  }
  return { slots, types };
}

function checkFormats(dir) {
  // Sampled focus shares and stencil are unsigned, but the views have
  // different widths. Storage images must retain their exact formats.
  const unknown = 0, rgba16f = 2, rgba32ui = 30, rgba16ui = 31;
  for (const [name, slot, scalar, ms, sampled, format] of [
    ['focus-ps', '0:5', 'u32', 0, 1, unknown],
    ['outline-find-ps', '0:2', 'u32', 0, 1, unknown],
    ['outline-find4-ps', '0:2', 'u32', 1, 1, unknown],
    ['focus-half', '0:6', 'f32', 0, 2, rgba16f],
    ['focus-half', '0:7', 'u32', 0, 2, rgba16ui],
  ]) {
    const file = join(dir, `${name}.spv`);
    const check = data => {
      const image = spirv(data).types.get(slot);
      assert.ok(image, `ARC-06 ${file} missing image at ${slot}`);
      const { formatOffset, ...actual } = image;
      assert.deepEqual(actual, { scalar, dim: 1, ms, sampled, format },
        `ARC-06 ${file} image type or format mismatch at ${slot}`);
      return formatOffset;
    };
    const data = readFileSync(file);
    const offset = check(data);
    // Recreate the bad sampled format, or strip a required storage format.
    const wrong = Buffer.from(data);
    wrong.writeUInt32LE(sampled === 1 ? rgba32ui : unknown, offset);
    assert.throws(() => check(wrong), /image type or format mismatch/);
    check(data);
  }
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
  ['D3D12', 'dxil', dxil], ['Vulkan', 'spv', data => spirv(data).slots], ['WebGPU', 'wgsl', wgsl],
]) {
  const direct = backend === 'D3D12';
  const skip = missing ? `Missing ${missing}. Provide CMake, Ninja and Slang (SLANGC or PATH).`
    : direct && process.platform !== 'win32' ? 'Run the DXIL check on Windows with DXC' : false;
  const checks = backend === 'Vulkan' ? 'focus and outline bindings, sampled formats and storage formats' : 'focus bindings';
  test(`ARC-06 ${backend} validates emitted ${checks}`, { skip }, () => {
    const out = join(root, 'out');
    mkdirSync(out, { recursive: true });
    const dir = mkdtempSync(join(out, 'focus-bindings-'));
    cmake('-S', 'tools/staging/focus', '-B', dir, '-G', 'Ninja', `-DENGINE_NODE=${process.execPath}`,
      ...(compiler === 'slangc' ? [] : [`-DSLANGC=${resolve(compiler)}`]));
    cmake('--build', dir, '--target', backend, '--parallel', '1');
    if (backend === 'Vulkan') checkFormats(join(dir, 'shaders'));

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
