// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import { additions, exceptions, sources, violations } from './architecture.mjs';

const read = file => readFileSync(resolve(import.meta.dirname, '..', file), 'utf8');
const files = sources();
const guard = (pairs, entries = [], owners = []) => violations(new Map(pairs), entries, new Map(owners));
const owner = ['engine/device/passes/light.cpp', 'Lighting'];

test('ARC-08: contributors find one contract and the checks for all eight rules', () => {
  for (const file of ['AGENTS.md', 'CONTRIBUTING.md']) {
    assert.match(read(file), /\[[^\]]+\]\(ARCHITECTURE\.md\)/, file);
    assert.ok(read(file).includes('tools/architecture.test.mjs'), file);
  }
  const doc = read('ARCHITECTURE.md');
  assert.deepEqual([...doc.matchAll(/^### (ARC-\d+)\b/gm)].map(m => m[1]),
    ['ARC-01', 'ARC-02', 'ARC-03', 'ARC-04', 'ARC-05', 'ARC-06', 'ARC-07', 'ARC-08']);
  assert.ok(doc.includes('(tools/architecture.test.mjs)'));
});

test('ARC-01/02/05: renderer dependencies and native operations have declared owners', () => {
  for (const path of ['engine/CMakeLists.txt', 'engine/render/renderer.hpp', 'engine/device/device.hpp',
    'engine/cmake/install.cmake', 'engine/device/raster-options.def']) assert.ok(files.has(path), 'Missing source input ' + path);
  assert.deepEqual(violations(files), []);
});

test('ARC-01: protect CPU preparation, hardware primitives, graph and installed headers', () => {
  const edges = guard([
    ['engine/render/view.hpp', '#include "helper.hpp"'],
    ['engine/render/helper.hpp', '#include "../device/device.hpp"'],
    ['engine/device/rhi/resource.hpp', '#include <engine/render/scene.hpp>'],
    ['engine/device/graph/order.cpp', '#include "../passes/light.hpp"'],
    ['engine/device/device.hpp', '#include "rhi/resource.hpp"'],
    ['engine/device/x.def', '#include "graph/hidden.hpp"'],
    ['engine/device/graph/hidden.hpp', '#pragma once'],
    ['engine/CMakeLists.txt', 'target_link_libraries(engine-render INTERFACE glm::glm engine::device)'],
    ['engine/cmake/install.cmake', 'install(FILES device/graph/order.hpp DESTINATION include/engine)'],
  ]).join('\n');
  for (const rejection of [/view\.hpp: .*device\/device\.hpp/, /resource\.hpp: .*render\/scene\.hpp/,
    /order\.cpp: .*passes\/light\.hpp/, /device\.hpp: .*rhi\/resource\.hpp/, /engine-render -> engine::device/,
    /x\.def: .*graph\/hidden\.hpp/,
    /remove private implementation headers/]) assert.match(edges, rejection);
});

test('ARC-02/05: reject unknown owners, indirect escapes and cross-adapter calls', () => {
  const edges = guard([
    ['engine/device/passes/fog.cpp', 'void fog() {}'],
    ['engine/device/rogue/filter.cpp', 'void filter() {}'],
    [owner[0], '#include "../helper.hpp"\nvoid draw() { renamed(); }'],
    ['engine/device/helper.hpp', 'void renamed() { vkCmdDraw(cmd, 3, 1, 0, 0); }'],
    ['engine/device/webgpu/filter.cpp', '#include "../d3d12/pipeline.hpp"'],
    ['engine/device/graph/immediate.cpp', 'void kick() { list->Dispatch(1,1,1); }'],
  ], [], [owner]).join('\n');
  for (const rejection of [/fog\.cpp: .*owner/, /rogue\/filter\.cpp: .*layer/, /helper\.hpp: .*vkCmdDraw/,
    /webgpu\/filter\.cpp: .*d3d12/, /immediate\.cpp: .*Dispatch/]) assert.match(edges, rejection);
});

test('ARC-02/05: a new stock operation reuses a command without adapter changes', () => {
  const operation = [
    ['engine/device/rhi/list.hpp', 'struct List { void issue(); };'],
    ['engine/device/graph/work.hpp', '#include "../rhi/list.hpp"'],
    ['engine/device/vulkan/list.cpp', '#include "../rhi/list.hpp"\nvoid List::issue() { vkCmdDraw(cmd,3,1,0,0); }'],
  ];
  assert.deepEqual(guard(operation), []);
  assert.deepEqual(guard([...operation, [owner[0], '#include "../graph/work.hpp"\nvoid light(List& list) { list.issue(); }']], [], [owner]), []);
});

test('ARC-02/05: only shared submission can publish a view and only the adapter can log a browser warning', () => {
  for (const api of ['webgpu', 'd3d12', 'vulkan']) {
    const path = 'engine/device/' + api + '/transport.cpp';
    for (const code of ['bool Pipeline::submit() {}', 'activeSky.lightAge = 0;', 'activeLayer = layer;'])
      assert.match(guard([[path, code]]).join('\n'), /ARC-02.*publish camera results/);
  }
  const warn = guard([['engine/device/transport.cpp', '#include <emscripten/emscripten.h>\nvoid warn() { emscripten_log(1, "warn"); }']]).join('\n');
  assert.match(warn, /ARC-05.*native include/);
  assert.match(warn, /ARC-05.*emscripten_log/);
});

test('ARC-04/05: the borrowed frame contract permits declarations but no new native calls', () => {
  const entry = exceptions.find(e => e.symbol === 'LastPass::Frame');
  const code = files.get(entry.file);
  const check = body => guard([[entry.file, body], [entry.test, files.get(entry.test)]], [entry]);
  assert.deepEqual(check(code), []);
  assert.match(check(code + '\nstruct Leak { VkQueue queue = VK_NULL_HANDLE; };').join('\n'), /ARC-05.*VkQueue/);
  assert.match(check(code + '\nvoid flush() { vkQueueWaitIdle(queue); }').join('\n'), /ARC-05.*vkQueueWaitIdle/);
});

test('ARC-08: reject broadened, unowned, expired and obsolete exceptions, allow removals', () => {
  const original = exceptions[0];
  const broad = { ...original, symbol: '*' };
  assert.deepEqual(additions(exceptions, exceptions.slice(1)), []);
  assert.equal(additions(exceptions, [broad]).length, 1);
  assert.equal(additions(exceptions, [{ ...original, safety: 'any' }]).length, 1);
  const review = change => violations(files, [{ ...original, ...change }, ...exceptions.slice(1)]).join('\n');
  assert.match(review(broad), /unregistered/);
  assert.match(review({ owner: '' }), /owner/);
  assert.match(review({ test: 'engine/device/absent-tests.cpp' }), /test/);
  assert.match(review({ expires: '2000-01-01' }), /expired/);
  assert.match(review({ symbol: 'retired' }), /stale/);
});

// The compiled schedule test covers every binding, dispatch count and repeated
// level. Refuse an independent adapter sequence even if its output still matches.
test('ARC-02/03/07: all three focus encoders consume the shared schedule', () => {
  assert.ok(files.has('engine/device/tests/passes/focus-tests.cpp'));
  assert.ok(!exceptions.some(e => e.operation === 'layered blur'));
  for (const [file, legacy] of [
    ['d3d12/focus.hpp', 'run(GATHER, gather.Get(), sizes.layer, {});'],
    ['webgpu/focus.hpp', 'run(gather, groups.gather, sizes.layer);'],
    ['vulkan/focus.cpp', 'run(focus.gather, gather, behind, front.image);'],
  ]) {
    const path = 'engine/device/' + file;
    const source = files.get(path);
    const records = /fx::Recording\s+recording\([^;]*\bschedule\b[^;]*\);[^]*?\brecording\.encode\(/;
    assert.match(source, records, 'Missing schedule recording in ' + file);
    assert.doesNotMatch(source.replace('recording.encode(', 'encode('), records);
    const changed = new Map(files);
    changed.set(path, source + '\n' + legacy);
    assert.ok(violations(changed).some(reason => reason.includes(path) && reason.includes('layered blur')));
  }
});

test('ARC-06/07: gather reads every level and the spread map at its declared register', () => {
  const shader = read('engine/device/shaders/focus.slang');
  function bindings(text) {
    const gather = text.match(/#ifdef\s+GATHER\b([^]*?)#endif/)[1];
    const slots = gather.matchAll(/\[\[vk::binding\((\d+),0\)\]\]\s*Texture2D<float4>\s+(\w+)\s*:\s*register\(t(\d+)\)/g);
    const reads = Array.from(slots, ([, binding, name, slot]) => [name, +binding, +slot]);
    assert.deepEqual(reads, [['focusLevel0', 1, 0], ['focusLevel1', 2, 1], ['focusLevel2', 3, 2],
      ['focusLevel3', 4, 3], ['focusNear', 5, 4]], 'ARC-06: restore the focus gather input bindings');
  }
  bindings(shader);
  assert.throws(() => bindings(shader.replace('focusNear : register(t4)', 'focusNear')), /ARC-06/);
});
