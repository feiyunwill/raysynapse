import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const device = new URL('../engine/device/', import.meta.url);
const read = (name) => readFileSync(new URL(name, device), 'utf8');

function recordBody(source) {
  const start = source.indexOf('bool record(const Packet&');
  assert.ok(start >= 0, 'record() not found');
  const end = source.indexOf('\nPipeline::Pipeline(', start);
  const slice = end > start ? source.slice(start, end) : source.slice(start);
  return slice.replace(/\/\*[^]*?\*\/|\/\/[^\n]*/g, '');
}

const strip = source => source.replace(/\/\*[^]*?\*\/|\/\/[^\n]*/g, '');
const shared = read('passes/view-constants.hpp');

// viewConstants turns the depth around as its last step and reads the matrix nowhere before.
function checkShared(source) {
  const body = strip(source.slice(source.indexOf('viewConstants(const Packet&')));
  const reversed = /if \(view\.reversed\)\s*reverseDepth\(frame, packet\.clipPlanes\);/.exec(body);
  assert.ok(reversed, 'viewConstants: missing reverseDepth(frame, ...)');
  const before = body.slice(0, reversed.index);
  assert.doesNotMatch(before, /\bframe\.vp\b/, 'viewConstants: frame.vp is read before reverseDepth(frame, ...)');
  assert.doesNotMatch(before, /\b(?:contactView|cloudDepth|rayView|volumeScene|mirrorConstants)\(/, 'viewConstants: a reader comes before reverseDepth(frame, ...)');
  assert.match(body.slice(reversed.index + reversed[0].length), /^\s*return frame;\s*\}/, 'viewConstants: reverseDepth(frame, ...) must be the last step');
}

function checkOrder(source, label) {
  const body = recordBody(source);
  const init = body.match(/auto\s+(\w+)\s*=\s*detail::viewConstants\(([^;]*)\);/);
  assert.ok(init, `${label}: missing detail::viewConstants() frame setup`);
  const frame = init[1];
  assert.match(init[2], /\.reversed = reverse\b/, `${label}: detail::viewConstants must know the depth direction`);
  assert.doesNotMatch(body, /detail::constants\(/, `${label}: a second frame would keep the forward depth`);
  assert.doesNotMatch(body, new RegExp(`detail::reverseDepth\\(\\s*${frame}\\s*,`), `${label}: ${frame} is reversed twice`);
  const contact = new RegExp(`lightPlan\\.contact\\(\\s*${frame}\\s*,`).exec(body);
  assert.ok(contact, `${label}: missing lightPlan.contact(${frame}, ...)`);
  assert.ok(init.index < contact.index, `${label}: detail::viewConstants must come before lightPlan.contact(${frame}, ...)`);
  assert.doesNotMatch(body, /\bcontactView\(/, `${label}: the view plan calls contactView`);
}

test('both transports reverse frame depth before contactView', () => {
  checkShared(shared);
  // The plan hands contactView the constants that the adapter gave it, and never turns the depth itself.
  const plan = strip(read('passes/view-plan.hpp'));
  assert.match(plan, /contact\(Constants& frame, [^)]*\) const \{\s*return contactView\(frame, effects, touching,/);
  assert.doesNotMatch(plan, /reverseDepth/);
  for (const file of ['webgpu/transport.cpp', 'd3d12/transport.cpp'])
    checkOrder(read(file), file);
});

test('Vulkan draws with the frame that viewConstants reversed', () => {
  const transport = strip(read('vulkan/transport.cpp')), passes = strip(read('vulkan/transport-passes.cpp'));
  assert.match(transport, /const auto frame = detail::viewConstants\(packet, exposed, effects, view\);/);
  assert.match(passes, /\.reversed = p\.reversed\}/);
  assert.match(passes, /auto frame = constants;/);
  for (const source of [transport, passes])
    assert.doesNotMatch(source, /detail::(?:reverseDepth|constants)\(/);
});

test('the contract rejects contactView before reverseDepth on the frame', () => {
  const sample = setup => `
bool record(const Packet& packet) {
    ${setup}
}
Pipeline::Pipeline() {}
`;
  const good = 'auto uniforms = detail::viewConstants(packet, light, effects, {.reversed = reverse});';
  const contact = 'const auto plan = lightPlan.contact(uniforms, packet, effects, reverse);';
  checkOrder(sample(good + contact), 'right order');
  assert.throws(() => checkOrder(sample(contact + good), 'wrong-order'), /must come before/);
  assert.throws(() => checkOrder(sample(good.replace('.reversed = reverse', '') + contact), 'forward'), /depth direction/);
  assert.throws(() => checkOrder(sample(good + contact + 'if (reverse) detail::reverseDepth(uniforms, packet.clipPlanes);'), 'twice'), /reversed twice/);
  assert.throws(() => checkOrder(sample(good.replace('viewConstants', 'constants') + contact), 'by hand'), /missing detail::viewConstants/);
  const step = '    if (view.reversed)\n        reverseDepth(frame, packet.clipPlanes);\n';
  assert.ok(shared.includes(step));
  assert.throws(() => checkShared(shared.replace(step, '')), /missing reverseDepth/);
  assert.throws(() => checkShared(shared.replace(step, '    auto m = frame.vp;\n' + step)), /read before/);
  assert.throws(() => checkShared(shared.replace(step, step + '    configureAtmosphere(frame, effects);\n')), /last step/);
});
