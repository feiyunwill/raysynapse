// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import { additions, exceptions, sources, violations } from './architecture.mjs';

const read = file => readFileSync(resolve(import.meta.dirname, '..', file), 'utf8');
const files = sources();
const guard = (pairs, entries = [], owners = [], native = {}) =>
  violations(new Map(pairs), entries, new Map(owners), native);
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

test('ARC-01: installed adapter headers keep their complete include chain', () => {
  const sources = [
    ['engine/cmake/install.cmake', read('engine/cmake/install.cmake')],
    ['engine/device/vulkan/light-points.hpp', '#include "helper.hpp"'],
    ['engine/device/vulkan/helper.hpp', '#include "../passes/lighting.hpp"'],
    ['engine/device/vulkan/occlusion.hpp', '#include "../passes/lighting.hpp"'],
    ['engine/device/passes/lighting.hpp', '#pragma once'],
    ['engine/device/vulkan/light-points.cpp', '#include "occlusion.hpp"'],
  ];
  const inspect = () => guard(sources, [], [['engine/device/passes/lighting.hpp', 'Lighting']]);
  const errors = inspect();
  assert.ok(errors.some(line => /helper\.hpp: .*passes\/lighting\.hpp/.test(line)), errors.join('\n'));
  assert.ok(errors.some(line => /light-points\.hpp: .*passes\/lighting\.hpp/.test(line)), errors.join('\n'));
  assert.ok(!errors.some(line => /occlusion\.hpp:|light-points\.cpp:/.test(line)));
  sources.push(['engine/input/backend.hpp', '#pragma once']);
  sources[2][1] = '#include "../../input/backend.hpp"';
  assert.ok(inspect().some(line => /light-points\.hpp: .*input\/backend\.hpp/.test(line)));
  sources[2][1] = '#pragma once';
  assert.deepEqual(inspect(), []);
  sources[0][1] = 'install(DIRECTORY renamed DESTINATION include)';
  assert.ok(inspect().some(line => line.includes('identify the SDK header installation')));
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
  const native = { 'engine/device/vulkan/list.cpp': { 'List::issue': 'vkCmdDraw' } };
  assert.deepEqual(guard(operation, [], [], native), []);
  const shared = [owner[0], '#include "../graph/work.hpp"\nvoid light(List& list) { list.issue(); }'];
  assert.deepEqual(guard([...operation, shared], [], [owner], native), []);
});

test('ARC-05: native classification follows the operation, count, scope and adapter source', () => {
  const path = 'engine/device/d3d12/encode.hpp';
  const native = { [path]: { 'Light::record': 'Dispatch SetPipelineState' } };
  const body = 'list->Dispatch(1,1,1); list->SetPipelineState(pso);';
  const code = 'struct Light { void record() { ' + body + ' } };';
  const check = (text, file = path) => guard([[file, text]], [], [], native).join('\n');
  assert.equal(check(code), '');
  assert.equal(check('// c->Draw();\n' + code.replace('Dispatch', ' /* comment */ Dispatch\n')
    + '\nconst char* text = R"msg(list->Draw();)msg";'), '');
  assert.match(check(code.replace(body, body + ' list->Dispatch(2,2,2);')), /Light::record.*Dispatch\*2/);
  assert.match(check(code.replace('Dispatch', 'ExecuteIndirect')), /Light::record.*ExecuteIndirect/);
  assert.match(check(code.replace(body, 'auto call = &Alias::Dispatch; list->SetPipelineState(pso);')),
    /Light::record.*-Dispatch \+ref\.Dispatch/);
  assert.match(check(code.replace('record', 'moved')), /Light::moved.*Dispatch/);
  assert.match(check(code, 'engine/device/d3d12/moved.hpp'), /moved.hpp.*Dispatch/);
  assert.match(check(''), /remove.*Dispatch|stale/);
  assert.match(guard([], [], [], native).join('\n'), /stale/);
  assert.match(guard([[owner[0], code]], [], [owner], { [owner[0]]: native[path] }).join('\n'), /move .*Dispatch/);
  assert.equal(check(code), '');
});

test('ARC-05: native references survive aliases, conditional constructors and JS property syntax', () => {
  const conditional = '#if DEBUG\nPass::Pass(int) {\n#else\nPass::Pass() {\n#endif\n}\n';
  for (const [file, text, expected] of [
    ['vulkan/copy.cpp', 'auto emit = &vkCmdCopyBuffer; emit(cmd);', /vkCmdCopyBuffer/],
    ['vulkan/copy.hpp', 'PFN_vkCmdDraw indirect{};', /PFN_vkCmdDraw/],
    ['vulkan/copy.cpp', 'ctx.rays.build(cmd, 1, &info, &ranges);', /pfn\.build/],
    ['d3d12/list.inl', 'using Alias = List; auto call = &Alias::ResourceBarrier;', /ResourceBarrier/],
    ['d3d12/list.cpp', 'auto& out = command; out.CopyTextureRegion(a,b);', /CopyTextureRegion/],
    ['webgpu/list.cpp', conditional + 'void Pass::run() { enc.DrawIndexed(3); }', /Pass::run.*DrawIndexed/],
    ['webgpu/list.cpp', 'EM_JS(void, submit_frame, (), { gpu.queue.submit([]); });', /submit_frame.*submit/],
    ['webgpu/list.mjs', 'const issue = pass["dispatchWorkgroups"].bind(pass);', /dispatchWorkgroups/],
    ['webgpu/list.js', 'const { drawIndexed: issue } = pass; issue(3);', /drawIndexed/],
    ['webgpu/list.cpp', 'void A::draw() { EM_ASM(gpu.queue.submit([])); }', /ARC-05.*braces/],
    ['webgpu/list.cpp', 'void A::draw() { MAIN_THREAD_EM_ASM("gpu.queue.submit([])"); }', /ARC-05.*braces/],
    ['webgpu/list.cpp', 'void A::draw() { EM_ASM_INT({ if (ready) pass.draw(3); return 1; }); }', /A::draw.*draw/],
    ['webgpu/list.cpp', 'EM_ASYNC_JS(void, submit_frame, (), { gpu.queue.submit([]); });', /submit_frame.*submit/],
    ['webgpu/list.cpp', 'void A::draw() { MAIN_THREAD_EM_ASM({ cmd.finish(); }); }', /A::draw.*finish/],
    ['webgpu/list.mjs', 'encoder?.copyBufferToTexture(a,b,c);', /copyBufferToTexture/],
  ]) {
    const errors = guard([['engine/device/' + file, text]]).join('\n');
    assert.match(errors, expected, file + ' missed ' + text);
  }
  assert.deepEqual(guard([[owner[0], 'void run() { list.drawIndexed(3); queue.submit(); }']], [], [owner]), []);
});

test('ARC-01/05: moving native work behind another include or JS import still fails', () => {
  const issues = guard([
    ['engine/device/d3d12/list.cpp', '#include <bridge/helper.hpp>'],
    ['engine/bridge/helper.hpp', '#include "impl.ipp"\n#include "../device/vulkan/record.hpp"'],
    ['engine/bridge/impl.ipp', 'void copy() { renamed->CopyResource(a,b); }'],
    ['engine/device/vulkan/record.hpp', 'void record();'],
    ['engine/device/webgpu/filter.mjs', 'import { record } from "../../bridge/pass.mjs";'],
    ['engine/bridge/pass.mjs', 'export function record() { pass.draw(3); }'],
    [owner[0], '#define PASS "hidden.hpp"\n#include PASS'],
  ], [], [owner]).join('\n');
  assert.match(issues, /list\.cpp.*impl\.ipp.*CopyResource/);
  assert.match(issues, /list\.cpp.*vulkan\/record/);
  assert.match(issues, /filter\.mjs.*pass\.mjs.*draw/);
  assert.match(issues, /light\.cpp.*literal include/);
});

test('ARC-05: adding a native command to each existing stock lowering fails independently', () => {
  const modified = new Map(files);
  for (const [source, statement] of [
    ['d3d12/focus.hpp', 'list->Dispatch(1,1,1);'],
    ['vulkan/focus.cpp', 'vkCmdDraw(cmd, 3, 1, 0, 0);'],
    ['webgpu/focus.hpp', 'encoder.Draw(3);'],
    ['webgpu/particles.mjs', 'pass.dispatchWorkgroups(1);'],
  ]) {
    const path = 'engine/device/' + source;
    assert.ok(files.has(path));
    modified.set(path, files.get(path) + '\n' + statement);
  }
  const path = 'engine/device/webgpu/map-scene.hpp';
  const commit = 'Module.mapRetirement.commit($0, false);';
  assert.ok(files.get(path).includes(commit));
  modified.set(path, files.get(path).replace(commit, 'Module.preinitializedWebGPUDevice.queue.submit([]); ' + commit));
  const issues = violations(modified);
  assert.ok(issues.some(issue => issue.includes(path) && issue.includes('+submit')));
  assert.equal(issues.length, 5, issues.join('\n'));
  for (const op of ['Dispatch', 'vkCmdDraw', 'Draw', 'dispatchWorkgroups'])
    assert.ok(issues.some(issue => issue.includes('ARC-05') && issue.includes(op)), op);
});

test('ARC-02/05: only shared submission can publish a view and only the adapter can log a browser warning', () => {
  for (const api of ['webgpu', 'd3d12', 'vulkan']) {
    const path = 'engine/device/' + api + '/transport.cpp';
    for (const code of ['bool Pipeline::submit() {}', 'activeSky.lightAge = 0;', 'activeLayer = layer;'])
      assert.match(guard([[path, code]]).join('\n'), /ARC-02.*publish camera results/);
  }
  for (const macro of ['EM_ASM_INT', 'EM_ASM_PTR', 'MAIN_THREAD_EM_ASM_DOUBLE', 'MAIN_THREAD_ASYNC_EM_ASM']) {
    const input = 'void run() { ' + macro + '({ return currentSize(); }); }';
    const failure = guard([['engine/device/view.cpp', input]]).join('\n');
    assert.match(failure, /ARC-05.*EM_ASM/);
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
  const pair = [original.file, original.test].map(path => [path, files.get(path)]);
  const review = change => guard(pair, [{ ...original, ...change }]).join('\n');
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
  const changed = new Map(files);
  const expected = [];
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
    changed.set(path, source + '\n' + legacy);
    expected.push(path);
  }
  const problems = violations(changed);
  for (const path of expected)
    assert.ok(problems.some(reason => reason.includes(path) && reason.includes('layered blur')));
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
