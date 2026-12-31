// SPDX-License-Identifier: MIT
// Draw image profiles in a browser and keep their pictures, as the native programs do.
// node tests/webgpu-profile.mjs <profiles-dir> <profile> <new-output-dir> [--software]
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {createServer} from 'node:http';
import {createRequire} from 'node:module';
import {basename, extname, isAbsolute, join, resolve, sep} from 'node:path';

const types = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json'};
const software = /swiftshader|llvmpipe|lavapipe|basic render|\bwarp\b/i;

function serve(root) {
  return createServer((request, response) => {
    const {pathname} = new URL(request.url, 'http://127.0.0.1');
    const file = resolve(root, '.' + (pathname === '/' ? '/index.html' : decodeURIComponent(pathname)));
    if (request.method !== 'GET' || !file.startsWith(root + sep) || !types[extname(file)] || !existsSync(file))
      return response.writeHead(404).end();
    response.writeHead(200, {'Content-Type': types[extname(file)], 'Cache-Control': 'no-store'}).end(readFileSync(file));
  });
}

export async function drawProfile(folder, profile, output, option = '') {
  const pw = process.env.PLAYWRIGHT_PATH;
  assert(!pw || isAbsolute(pw), 'Set PLAYWRIGHT_PATH to an absolute Playwright module path');
  const {chromium} = createRequire(import.meta.url)(pw || 'playwright');
  const root = resolve(folder);
  for (const file of ['index.html', 'profiles.js', 'profiles.wasm', join(profile, 'shaders.json')])
    assert(existsSync(join(root, file)), `Build the engine-web-profiles target. Missing ${join(root, file)}`);
  mkdirSync(output, {recursive: true});
  const server = serve(root).listen(0, '127.0.0.1');
  let browser;
  try {
    await once(server, 'listening');
    const args = ['--enable-unsafe-webgpu', '--force-high-performance-gpu', '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'];
    if (process.platform === 'win32') args.push('--use-angle=d3d11');
    browser = await chromium.launch({channel: 'chromium', args});
    const session = await browser.newBrowserCDPSession();
    const {gpu} = await session.send('SystemInfo.getInfo');
    await session.detach();
    const page = await browser.newPage({viewport: {width: 640, height: 480}, deviceScaleFactor: 1});
    const failures = [];
    page.on('pageerror', error => failures.push(error.message));
    page.on('crash', () => failures.push('The page crashed'));
    const query = new URLSearchParams({profile, ...option && {option}});
    await page.goto(`http://127.0.0.1:${server.address().port}/?${query}`);
    const info = await page.evaluate(() => window.ready.then(({adapter}) => adapter));
    const vendor = {nvidia: 0x10de, amd: 0x1002, intel: 0x8086}[info.vendor];
    const card = gpu.devices.find(device => device.vendorId === vendor)?.deviceString;
    assert(card && !software.test(card), 'Hardware WebGPU required, got ' + JSON.stringify(info));
    console.log(`WebGPU on ${card} (${info.vendor} ${info.architecture}), Chromium ${browser.version()}`);
    const {code, lines, errors, files} = await page.evaluate(() => window.run());
    for (const line of lines) console.log(line);
    for (const [name, text] of Object.entries(files)) {
      assert.equal(basename(name), name);
      writeFileSync(join(output, name), Buffer.from(text, 'base64'));
    }
    failures.push(...errors);
    if (failures.length) throw new Error(`${profile} reported ${failures.length} browser errors\n${failures.join('\n')}`);
    if (code) throw new Error(`${profile} exited with ${code}. ${lines.at(-1) ?? ''}`);
    console.log(`${profile} kept ${Object.keys(files).length} files`);
  } finally {
    await browser?.close();
    server.close();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) {
  const [folder, profile, output, option, extra] = process.argv.slice(2);
  if (!folder || !profile || !output || extra || (option && option !== '--software')) {
    console.error('Use node tests/webgpu-profile.mjs <profiles-dir> <profile> <new-output-dir> [--software]');
    process.exit(1);
  }
  try {
    await drawProfile(folder, profile, resolve(output), option);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
