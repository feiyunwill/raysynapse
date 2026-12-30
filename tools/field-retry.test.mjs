// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

// A camera wait or a missed canvas can still submit earlier work. The
// caller retries the same simulation tick, including its snapshot tag.
const path = new URL('../engine/device/webgpu/transport.cpp', import.meta.url);
const source = readFileSync(path, 'utf8').replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '');
const start = source.indexOf('bool record(const Packet&');
const end = source.indexOf('Pipeline::Pipeline(', start);
assert.ok(start >= 0 && end > start, 'Find the WebGPU pipeline recording');
const record = source.slice(start, end);
const calls = [...record.matchAll(/\b(field\.copies\.available|field\.schedule\.(?:prepare|submitted)|encodeField|snapshot->(?:encode|submitted)|ScenePass::submit|sendUnseen)\s*\(/g)]
  .map(match => match[1]);

test('D3D12 checks actual completion before rewriting either forward upload slot', () => {
  const dx = readFileSync(new URL('../engine/device/d3d12/device.cpp', import.meta.url), 'utf8');
  function check(text) {
    const draw = text.slice(text.indexOf('void submit(const render::FramePacket'), text.indexOf('d3d12::List& open('));
    const views = text.slice(text.indexOf('d3d12::List& open('), text.indexOf('void release(Views&'));
    for (const part of [draw, views]) {
      const prefix = part.slice(0, part.indexOf('slot.stageVertices('));
      assert.match(prefix, /context\.wait\(slot\.serial\);/);
      assert.match(prefix, /context\.finished\(slot\.serial\) \? slot\.serial : 0/);
      assert.match(prefix, /fw::retire\(flight, (completed|context\.finished\(slot\.serial\) \? slot\.serial : 0)\);/);
    }
  }
  check(dx);
  assert.throws(() => check(dx.replace('context.finished(slot.serial) ? slot.serial : 0', 'slot.serial')));
  assert.throws(() => check(dx.replace('fw::retire(flight, completed)', 'fw::retire(flight, slot.serial)')));
});

test('Vulkan checks the camera fence before changing any focus descriptor', () => {
  const vk = readFileSync(new URL('../engine/device/vulkan/transport-passes.cpp', import.meta.url), 'utf8');
  function check(text) {
    const start = text.indexOf('void TransportPasses::render(');
    const prepare = text.indexOf('p.mapping->prepare(', start);
    assert.ok(start > 0 && prepare > start);
    assert.match(text.slice(start, prepare),
      /flightImports\.retire\(\[&\]\(auto serial\) \{ return p\.context\.finished\(serial\); \}\)/);
  }
  check(vk);
  assert.throws(() => check(vk.replace('return p.context.finished(serial);', 'return serial <= camera.lastSerial;')));
});

test('Vulkan publishes camera resources only on queue acceptance, including presentation failure', () => {
  const vk = readFileSync(new URL('../engine/device/vulkan/transport-passes.cpp', import.meta.url), 'utf8');
  // The Vulkan diagnostic covers trackSubmission with success, rejection,
  // presentation failure and device loss. Check the real callback wiring.
  function check(text) {
    const render = text.slice(text.indexOf('void TransportPasses::render('), text.indexOf('void TransportPasses::present('));
    const start = render.indexOf('const auto accepted =');
    const end = render.indexOf('cameraWork.seal(true);', start);
    assert.ok(start > 0 && end > start);
    const accept = render.slice(start, end);
    assert.match(render.slice(end), /p\.timing\.submitChecked\([^;]+, accepted,\s*\[&\] \{ flightImports\.rejected\(\);/);
    for (const statement of [
      'flightImports.submitted(serial);', 'camera.lastSerial = serial;', 'upscale->submitted();',
      'p.trace->submitted();', 'p.rays->submitted();', 'overlay->submitted();', 'p.hudSerial = serial;',
      'p.outlineSerial = serial;', 'p.mapping->submitted(view, serial);', 'camera.write ^= 1;', 'camera.valid = returned;',
    ]) {
      assert.ok(accept.includes(statement), statement);
      assert.equal(render.split(statement).length, 2, `Duplicate publication of ${statement}`);
    }
  }
  check(vk);
  assert.throws(() => check(vk.replace('upscale->submitted();', '')));
  assert.throws(() => check(vk.replace('camera.valid = returned;', 'camera.valid = true;')));
  assert.throws(() => check(vk.replace('cameraWork.seal(true);', 'cameraWork.seal(true); p.trace->submitted();')));
});

test('Vulkan capture and benchmark read only the last successful window submission', () => {
  const pipeline = readFileSync(new URL('../engine/device/vulkan/transport.cpp', import.meta.url), 'utf8');
  const passes = readFileSync(new URL('../engine/device/vulkan/transport-passes.cpp', import.meta.url), 'utf8');
  function check(text, work) {
    assert.match(work, /displaySerial\(\) const noexcept \{\s*return state->window->lastSerial;/);
    assert.match(work, /submitChecked\(display\(\)\.image, window\.color\.extent,[^{]*\{\s*window\.lastSerial = serial;/);
    assert.match(text, /hasPicture\(\) const noexcept \{\s*return lastPicture && lastPicture == passes->displaySerial\(\);/);
    assert.match(text, /passes->present\(hud,[^}]+impl_->lastPicture = impl_->passes->displaySerial\(\);/);
    assert.match(text, /if \(directView\)\s+impl_->lastPicture = impl_->passes->displaySerial\(\);/);
    for (const name of ['benchmarkWait', 'capture']) {
      const start = text.indexOf(`void Pipeline::${name}(`);
      assert.match(text.slice(start, text.indexOf('}', start)), /if \(!impl_->hasPicture\(\)\)\s*throw/);
    }
  }
  check(pipeline, passes);
  assert.throws(() => check(pipeline.replace('lastPicture ==', 'lastPicture <='), passes));
  assert.throws(() => check(pipeline, passes.replace('window.lastSerial = serial;', '')));
});

test('WebGPU camera and surface retries submit a prefix without changing the persistent field', () => {
  assert.ok(/const auto sendUnseen\s*=[^{}]+{\s*cameraWork\.seal\(false\);\s*const auto prefix = [^{}]+{[^{}]*queue\.Submit\([^;]+;\s*};\s*if \(media \|\| occluding\)\s*historySubmission\.observe\(gpu, prefix\);\s*else\s*prefix\(\);\s*submittedScene\(\);\s*return false;/.test(record),
    'The wait path must submit the earlier command prefix and report no picture');
  assert.ok(/if \(cameraPending\(\)[^;]+return sendUnseen\(\);/.test(record),
    'Missing late camera retry boundary');
  assert.ok(/if \(!surfaceImage\)\s*{[^{}]+return sendUnseen\(\);/.test(record),
    'Missing late canvas retry boundary');
  const last = calls.lastIndexOf('sendUnseen');
  assert.ok(last >= 0);
  assert.deepEqual(calls.slice(0, last + 1).filter(call => call !== 'sendUnseen').sort(),
    ['field.copies.available', 'field.schedule.prepare'],
    'An unseen prefix may admit a request but cannot clear, update, copy or publish it');
});

test('WebGPU publishes only encoded gas and fog on the accepted prefix or full submission', () => {
  const scene = [...record.matchAll(/\b(gasWork\.submitted|fogWork\.submitted|weatherRecording\.submitted|queue\.Submit|submittedScene|sendUnseen|volumes\.step|fog\.encode|lastPass->draw|ScenePass::submit)\s*\(/g)]
    .map(match => match[1]);
  assert.deepEqual(scene.slice(0, 5), ['gasWork.submitted', 'fogWork.submitted', 'weatherRecording.submitted', 'queue.Submit', 'submittedScene']);
  const gas = scene.indexOf('volumes.step');
  const fog = scene.indexOf('fog.encode');
  assert.ok(scene.indexOf('sendUnseen') < gas && gas < fog && fog < scene.lastIndexOf('sendUnseen'),
    'Exercise a wait both before simulation and after the medium is encoded');
  assert.deepEqual(scene.slice(scene.lastIndexOf('sendUnseen') + 1), ['lastPass->draw', 'ScenePass::submit', 'submittedScene']);
  assert.equal(scene.filter(step => step === 'submittedScene').length, 2);
  assert.match(record, /volumes\.step\([^;]+,\s*gasWork\);/);
  assert.match(record, /fog\.encode\([^;]+,\s*fogWork\);/);
});

test('WebGPU commits the field and the reserved snapshot exactly once after full submission', () => {
  const full = calls.slice(calls.lastIndexOf('sendUnseen') + 1);
  assert.deepEqual(full, ['encodeField', 'snapshot->encode', 'ScenePass::submit',
    'field.schedule.submitted', 'snapshot->submitted']);
  assert.ok(/snapshot->encode\(\s*gpu,\s*encoder,\s*field\.states\[fieldPlan\.result\],\s*fieldPlan\.copy\s*\)/.test(record),
    'Copy the state selected by the field plan');
  assert.ok(/snapshot->submitted\(\s*fieldPlan\.copy\s*\)/.test(record),
    'Publish the same planned snapshot');
});

test('WebGPU rejects late media failures before mutating another view', () => {
  assert.match(source, /void checkEdits\(\) const {\s*historySubmission\.check\([^;]+;\s*field\.submission\.check\(/);
  assert.match(record, /const bool occluding = !shadeAtPoints && occlusion\.ready\(\) && occlusion\.running\(\);/);
  assert.match(record, /const bool media = opened \|\| falling \|\| fog\.ready\(\) \|\| \(packet\.volumes && !packet\.volumes->empty\(\)\)/);
  assert.match(record, /field\.submission\.observe\(gpu, send\);\s*else\s*historySubmission\.observe\(gpu, send\)/);
  assert.match(source, /Pipeline::requireHistory\(\) const \{\s*impl_->checkEdits\(\);/);
  const api = readFileSync(new URL('../engine/device/transport.cpp', import.meta.url), 'utf8');
  assert.equal([...api.matchAll(/Pipeline::exposure\([^{}]*\) const \{[^{}]*requireHistory\(\);[^{}]*manualReading\(/g)].length, 2);
  assert.ok(record.indexOf('checkEdits();') >= 0 && record.indexOf('checkEdits();') < record.indexOf('queue.WriteBuffer('));
});

test('WebGPU validates prior submission and selects the requested slot before new queue writes', () => {
  const firstWrite = record.indexOf('queue.WriteBuffer(');
  assert.ok(firstWrite >= 0);
  const preparation = record.slice(0, firstWrite);
  assert.ok(/field\.checkSubmission\(\);[\s\S]+snapshot\s*=\s*field\.copies\.available\(packet\.field\.copy\.tag\);/.test(preparation),
    'Confirm the previous submission before admitting the same public tag');
  assert.ok(/field\.schedule\.prepare\([^;]+field\.copies\.index\(snapshot\)/.test(preparation),
    'Bind the actual free copy slot to the field plan');
});
