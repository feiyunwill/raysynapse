// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { checkControl, checkMode, matchModes, selectModes } from './modes.mjs';
import { cases, checkLog, compare, digest, fresh, grade, json, model, nativeControl, save, selfTest } from './check-native.mjs';

function requireHardware(info) {
  assert(info, 'No WebGPU adapter available');
  assert.equal(info.isFallbackAdapter, false, 'WebGPU fallback adapter or unavailable fallback status');
  assert.equal(info.vendor, 'nvidia', 'Unexpected WebGPU vendor');
  assert.equal(info.description, model, 'Unexpected WebGPU hardware');
  assert.equal(info.device, '0x2684', 'Unexpected WebGPU device ID');
  return [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ');
}

function testHardware() {
  const hardware = { vendor: 'nvidia', architecture: 'lovelace', device: '0x2684',
    description: model, isFallbackAdapter: false };
  assert.equal(requireHardware(hardware), 'nvidia lovelace 0x2684 ' + model);
  assert.throws(() => requireHardware(null), /No WebGPU/);
  for (const bad of [{ isFallbackAdapter: true }, { isFallbackAdapter: undefined },
    { description: 'SwiftShader' }, { description: '' }, { device: '0x0000' }, { vendor: 'google' }])
    assert.throws(() => requireHardware({ ...hardware, ...bad }), /WebGPU/);
  console.log('Passed synthetic WebGPU adapter checks.');
}

// This runs in Chromium only after checking the exact adapter that will create the device.
async function capture(adapter, files) {
  const device = await adapter.requestDevice();
  const errors = [];
  const fail = message => {
    errors.push(message);
    console.error(message);
  };
  device.lost.then(info => fail('WebGPU device lost ' + info.reason + ' ' + info.message));
  device.addEventListener('uncapturederror', event => fail('Uncaptured WebGPU error ' + event.error.message));
  const scopes = ['internal', 'out-of-memory', 'validation'];
  for (const type of scopes) device.pushErrorScope(type);
  const factory = (await import(location.origin + '/indexed.js')).default;
  const module = await factory({
    preinitializedWebGPUDevice: device,
    print: line => console.log(line),
    printErr: line => fail(line),
    onAbort: reason => fail('Module aborted ' + reason),
  });
  const tick = () => new Promise(resolve => setTimeout(resolve, 0));
  while (true) {
    if (errors.length) throw new Error(errors.join('\n'));
    const status = module._hardware_step();
    if (status === 1) break;
    if (status !== 0) throw new Error('Hardware step failed ' + status);
    await tick();
  }
  await device.queue.onSubmittedWorkDone();
  for (const type of scopes.reverse()) {
    const error = await device.popErrorScope();
    if (error) fail('WebGPU ' + type + ' error ' + error.message);
  }
  const frames = {};
  for (const name of files) {
    const data = module.FS.readFile('/' + name);
    frames[name] = btoa(data.reduce((s, byte) => s + String.fromCharCode(byte), ''));
  }
  await tick();
  if (errors.length) throw new Error(errors.join('\n'));
  const { maxBufferSize, maxTextureDimension2D } = device.limits;
  return { frames, limits: { maxBufferSize, maxTextureDimension2D } };
}

// One mode of the program, with a device that the page can replace. Only a loss that the mode asked for is no error.
async function captureMode(adapter, { name, control }) {
  const errors = [], requiredFeatures = ['timestamp-query'].filter(feature => adapter.features.has(feature));
  const open = async source => {
    const device = await source.requestDevice({ requiredFeatures });
    device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('WebGPU device lost ' + info.message); });
    device.addEventListener('uncapturederror', event => errors.push('Uncaptured WebGPU error ' + event.error.message));
    return device;
  };
  const log = [], factory = (await import(location.origin + '/indexed.js')).default;
  const module = await factory({
    preinitializedWebGPUDevice: await open(adapter),
    renewWebGPUDevice: async () => open(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })),
    print: line => log.push(line),
    printErr: line => errors.push(line),
    onAbort: reason => errors.push('Module aborted ' + reason),
  });
  const text = module.stringToNewUTF8(name);
  let status = 0;
  for (const end = performance.now() + 30_000; !status && !errors.length && performance.now() < end;) {
    status = module._hardware_mode(text, control);
    await new Promise(resolve => setTimeout(resolve, 0));
  }
  await module.preinitializedWebGPUDevice?.queue.onSubmittedWorkDone();
  await new Promise(resolve => setTimeout(resolve, 0));
  if (!status) errors.push('Mode did not finish');
  const frames = {};
  for (const file of module.FS.readdir('/').filter(file => /\.(rgba|words)$/.test(file)))
    frames[file] = btoa(module.FS.readFile('/' + file).reduce((s, byte) => s + String.fromCharCode(byte), ''));
  return { status, errors, log: log.join('\n') + '\n', frames };
}

export async function open(page, port) {
  await page.goto('http://127.0.0.1:' + port + '/');
  const adapter = await page.evaluateHandle(async () =>
    await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }) ?? null);
  const info = await adapter.evaluate(value => {
    if (!value) return null;
    const { vendor, architecture, device, description, isFallbackAdapter } = value.info;
    return { vendor, architecture, device, description, isFallbackAdapter };
  });
  return { adapter, info, identity: requireHardware(info) };
}

async function hardware(page, root, port) {
  const { adapter, info, identity } = await open(page, port);
  json(root, 'adapter.json', info);
  const { frames, limits } = await adapter.evaluate(capture, cases.map(([name]) => name));
  const bytes = {};
  for (const [file] of cases) {
    bytes[file] = Buffer.from(frames[file], 'base64');
    save(root, file, bytes[file]);
  }
  return { info, identity, bytes, limits };
}

async function hardwareModes(browser, root, port, names, native) {
  const { modes: control } = JSON.parse(readFileSync(join(native, 'modes.json'), 'utf8'));
  const results = {};
  for (const name of names) {
    assert(control[name], 'Run ' + name + ' on the native builds first');
    const execute = async mistake => {
      const page = await browser.newPage();
      const { adapter, identity } = await open(page, port);
      const result = await adapter.evaluate(captureMode, { name, control: Number(mistake) });
      await page.close();
      save(root, name + (mistake ? '-control' : '') + '.log', result.log + result.errors.join('\n'));
      assert.deepEqual(result.errors, [], name + ' reported errors');
      return { ...result, identity };
    };
    const { status, log, frames, identity } = await execute(false);
    assert.equal(status, 1, name + ' failed\n' + log);
    for (const [file, data] of Object.entries(frames)) save(root, file, Buffer.from(data, 'base64'));
    results[name] = checkMode(name, 'webgpu', log, identity, file => readFileSync(join(root, file)));
    matchModes(control, name, results[name], 'webgpu');
    const wrong = await execute(true);
    assert.equal(wrong.status, -1, name + ' accepted its deliberate mistake');
    const refusal = checkControl(name, wrong.log.match(/^Refused (.*)$/m)?.[1] ?? '');
    process.stdout.write(log);
    console.log('Passed ' + name + ' on webgpu ' + model, results[name]);
    console.log('Refused the mistake in ' + name + ' on webgpu: ' + refusal);
  }
  json(root, 'modes.json', { browser: browser.version(), adapter: model, modes: results });
}

// Serves these files to a browser that lasts as long as the call.
export async function visit(assets, use) {
  assert(process.env.PLAYWRIGHT_PATH, 'Set PLAYWRIGHT_PATH to the installed Playwright package directory');
  const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH);
  const server = createServer((request, response) => {
    const entry = assets.get(request.url);
    if (!entry || request.method !== 'GET') return response.writeHead(404).end();
    const [type, data] = entry;
    response.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store', 'Content-Length': Buffer.byteLength(data) });
    response.end(data);
  });
  let browser;
  try {
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    browser = await chromium.launch({ channel: 'chromium', headless: true,
      args: ['--enable-webgpu-developer-features', '--enable-unsafe-webgpu', '--force-high-performance-gpu',
        ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : [])] });
    return await use(browser, server.address().port);
  } finally {
    server.close();
    server.closeAllConnections();
    await browser?.close();
  }
}

export function pageOf(build) {
  const assets = new Map([['/', ['text/html', '<!doctype html><title>Indexed draw</title><link rel="icon" href="data:,"><canvas id="surface"></canvas>']]]);
  for (const [file, type] of [['indexed.js', 'text/javascript'], ['indexed.wasm', 'application/wasm'],
    ['indexed.data', 'application/octet-stream']]) assets.set('/' + file, [type, readFileSync(join(build, file))]);
  return assets;
}

async function run({ build, native, out, faults, modes }) {
  const control = modes ? undefined : nativeControl(native, faults);
  const assets = pageOf(build), root = fresh(out);
  if (modes) return await visit(assets, (browser, port) => hardwareModes(browser, root, port, selectModes(modes), native));
  const inputs = Object.fromEntries([...assets].slice(1).map(([file, [, data]]) => [file.slice(1), digest(data)]));
  const stdout = [], errors = [];
  let timeout;
  try {
    await visit(assets, async (browser, port) => {
      const page = await browser.newPage();
      page.on('pageerror', error => errors.push(error.message));
      page.on('console', msg => (msg.type() === 'error' ? errors : stdout).push(msg.text()));
      const watchdog = new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error('WebGPU capture exceeded 45 seconds')), 45_000);
      });
      const { info, identity, bytes, limits } = await Promise.race([
        hardware(page, root, port), watchdog,
      ]);
      await page.close();
      assert.equal(errors.length, 0, errors.join('\n'));
      checkLog(stdout.join('\n'), faults, identity);
      const frames = grade(bytes);
      compare(control, bytes, 'WebGPU');
      json(root, 'report.json', { browser: browser.version(), injected: faults, adapter: info, limits, inputs, frames });
      console.log('WebGPU captures match native controls in ' + root, info, frames);
    });
  } catch (error) {
    errors.push(error.message);
    throw error;
  } finally {
    clearTimeout(timeout);
    save(root, 'stdout.log', stdout.join('\n'));
    save(root, 'stderr.log', errors.join('\n'));
    if (errors.length) console.error('See ' + join(root, 'stderr.log'));
  }
}

const usage = 'node check-web.mjs --build <web-build> --native <native-output> --out <new-directory> [--faults]\n' +
  'node check-web.mjs --modes <all|name,name...> --build <web-build> --native <native-modes-output> --out <new-directory>\n' +
  'node check-web.mjs --self-test\nSet PLAYWRIGHT_PATH to the installed Playwright package directory.';
if (import.meta.main) {
  try {
    const { values } = parseArgs({ options: {
      build: { type: 'string' }, native: { type: 'string' }, out: { type: 'string' },
      help: { type: 'boolean' }, 'self-test': { type: 'boolean' }, faults: { type: 'boolean', default: false },
      modes: { type: 'string' },
    } });
    if (values.help) console.log(usage);
    else if (values['self-test']) {
      selfTest();
      testHardware();
    } else {
      assert(values.out && values.build && values.native, usage);
      await run(values);
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
