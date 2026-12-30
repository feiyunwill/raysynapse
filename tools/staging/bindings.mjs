// SPDX-License-Identifier: MIT
// Resource declarations in emitted programs. Live views still need a device check.
import assert from 'node:assert/strict';

// DXC's DxilPipelineStateValidation.h. The PSV0 part stores the byte sizes of
// the runtime info and each resource record. The tested programs use single registers.
export function dxil(data, { typedTexturesOnly = false } = {}) {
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
      const type = { 1: 's', 2: 'b', 3: 't', 5: 't', 6: 'u' }[word(row)]; // sampler, CBV, typed/structured SRV, typed UAV
      assert.ok(type, 'Unexpected DXIL resource type');
      const space = word(row + 4);
      if (typedTexturesOnly) {
        assert.ok([2, 3, 6].includes(word(row)), 'Expected constants or typed textures');
        assert.equal(space, 0, 'Expected register space 0');
      }
      assert.equal(word(row + 8), word(row + 12), 'Unexpected register range');
      slots.push((space ? space + ':' : '') + type + word(row + 8));
    }
    return slots;
  }
  assert.fail('No DXIL pipeline validation data');
}

export function spirv(data) {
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

export function wgsl(data) {
  const slots = [];
  for (const [attrs] of data.toString().matchAll(/(?:@(?:binding|group)\(\d+\)\s*){2}/g)) {
    const group = /@group\((\d+)\)/.exec(attrs);
    const binding = /@binding\((\d+)\)/.exec(attrs);
    assert.ok(group && binding, `Invalid WGSL resource attributes ${attrs}`);
    slots.push(`${group[1]}:${binding[1]}`);
  }
  return slots;
}
