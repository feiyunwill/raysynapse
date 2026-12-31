// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const read = name => readFileSync(new URL(`../engine/device/${name}`, import.meta.url), 'utf8')
  .replace(/\/\*[^]*?\*\/|\/\/[^\n]*/g, '');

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
