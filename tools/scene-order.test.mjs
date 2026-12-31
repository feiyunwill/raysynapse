// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const read = name => readFileSync(new URL(`../engine/device/${name}`, import.meta.url), 'utf8')
  .replace(/\/\*[^]*?\*\/|\/\/[^\n]*/g, '');

// Every adapter draws skin in a pass after the solid surfaces. The masks of
// the upscaler read that picture, and clouds lie over all of it.
const steps = {
  'd3d12/transport.cpp': ['draw(late.skin,', 'maskPlan.begin(', 'openSky.over('],
  'webgpu/transport.cpp': ['draw(cmds, late.skin,', 'maskPlan.begin(', 'openSky->over('],
  'vulkan/transport-passes.cpp': ['draw(p.late.skin,', 'maskPlan.begin(', 'opened->over('],
};

function ordered(source, calls) {
  let last = -1;
  for (const call of calls) {
    const at = source.indexOf(call);
    assert.ok(at >= 0, `Missing ${call}`);
    assert.equal(source.indexOf(call, at + 1), -1, `${call} is recorded twice`);
    assert.ok(at > last, `${call} comes too early`);
    last = at;
  }
}

test('skin, upscaler masks and clouds keep one order on every adapter', () => {
  for (const [file, calls] of Object.entries(steps))
    ordered(read(file), calls);
  const [skin, masks, clouds] = steps['vulkan/transport-passes.cpp'];
  assert.throws(() => ordered(`${clouds} ${skin} ${masks}`, [skin, masks, clouds]), /comes too early/);
  assert.throws(() => ordered(`${clouds} ${skin} ${masks} ${clouds}`, [skin, masks, clouds]), /recorded twice/);
});

test('the Vulkan camera depth holds skin beside the solid surfaces', () => {
  const source = read('vulkan/transport-passes.cpp');
  function check(text) {
    const start = text.indexOf('const auto drawDepth =');
    const body = text.slice(start, text.indexOf('vkCmdEndRenderPass(cmd);', start));
    assert.match(body, /for \([^)]*\{opaque, std::span<const unsigned>\(p\.late\.skin\)\}\)\s*materialPass\.depth\(meshBinding\(\), surfaces,/);
  }
  check(source);
  assert.throws(() => check(source.replace('{opaque, std::span<const unsigned>(p.late.skin)}', '{opaque}')));
});
