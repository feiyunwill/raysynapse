// SPDX-License-Identifier: MIT
// Techniques that no browser has (techniques.cpp): required and optional ray queries, and an upscaler of a driver.
//   node techniques.mjs <player> <new folder>   draws every step, then checks it
//   node techniques.mjs <folder>                checks a folder again
// Needs Playwright. Set PLAYWRIGHT_PATH if it is installed elsewhere.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'node:net';
import { join, resolve } from 'node:path';
import { PNG } from 'pngjs';

const RAYS = 'Inline ray queries are unavailable on WebGPU', DLSS = 'DLSS is unavailable on this backend';
const TOGETHER = 'Quality::rayShadows requires raster. Disable Tracing::automatic or Tracing::required';
const FSR31 = 4, BACKEND_UNAVAILABLE = 3; // UpscaleActive::fsr31 and UpscaleReason::backendUnavailable.
// What each step must say, and the step whose picture it has to match byte for byte.
const expected = {
  maps: { asked: 'nothing', refused: '', provider: 0, providerReason: 0 },
  'shadows-required': { asked: 'required', refused: RAYS, provider: 0, providerReason: 0, rays: true, like: 'maps' },
  'transport-required': { asked: 'required', refused: RAYS, provider: 0, providerReason: 0, like: 'maps' },
  'transport-automatic': { asked: 'automatic', refused: '', provider: 0, providerReason: 0, like: 'maps' },
  'upscaled-maps': { asked: 'nothing', refused: '', provider: FSR31, providerReason: 0 },
  'upscaled-automatic': { asked: 'automatic', refused: '', provider: FSR31, providerReason: 0, rays: true, like: 'upscaled-maps' },
  'upscaled-required': { asked: 'required', refused: RAYS, provider: FSR31, providerReason: 0, rays: true, like: 'upscaled-maps' },
  provider: { asked: 'nothing', refused: '', provider: FSR31, providerReason: BACKEND_UNAVAILABLE, detail: DLSS, like: 'upscaled-maps' },
};

async function capture(player, out) {
  mkdirSync(out);
  const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || 'playwright');
  const port = await new Promise((done) => {
    const probe = createServer().listen(0, '127.0.0.1', () => { const { port } = probe.address(); probe.close(() => done(port)); });
  });
  const server = spawn(process.execPath, [resolve(import.meta.dirname, '../../website/serve.mjs'), String(port), player]);
  const browser = await chromium.launch({ channel: 'chromium',
    args: ['--enable-unsafe-webgpu', '--force-high-performance-gpu', ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : [])] });
  try {
    const page = await browser.newPage({ viewport: { width: 480, height: 270 }, deviceScaleFactor: 1 });
    for (let tries = 0; ; ++tries) {
      try { await page.goto(`http://127.0.0.1:${port}/`); break; } catch (error) {
        if (tries === 30) throw error;
        await new Promise((done) => setTimeout(done, 100));
      }
    }
    const { adapter, steps } = await page.evaluate(() => window.ready), said = [];
    for (const [i, name] of steps.entries()) {
      said.push(await page.evaluate((step) => window.draw(step), i));
      writeFileSync(join(out, `${name}.png`), await page.locator('#view').screenshot());
    }
    writeFileSync(join(out, 'techniques.json'), JSON.stringify({ adapter, steps: said }, null, 1));
  } finally {
    await browser.close();
    server.kill();
  }
}

function check(folder) {
  const { adapter, steps } = JSON.parse(readFileSync(join(folder, 'techniques.json'), 'utf8'));
  const image = (name) => PNG.sync.read(readFileSync(join(folder, `${name}.png`))).data;
  assert.deepEqual(steps.map((s) => s.step), Object.keys(expected), 'steps are missing');
  console.log('adapter', adapter.description || `${adapter.vendor} ${adapter.architecture}`);
  for (const said of steps) {
    const want = expected[said.step];
    for (const key of ['asked', 'refused', 'provider', 'providerReason'])
      assert.equal(said[key], want[key], `${said.step}: ${key}`);
    assert.equal(said.together, want.refused && want.rays ? TOGETHER : '', `${said.step}: both kinds of rays`);
    assert.equal(said.providerDetail, want.detail ?? '', `${said.step}: detail of the provider`);
    assert.deepEqual([said.tracing, said.shadows, said.raysDrawn], [0, 'maps', 0], `${said.step}: rays drew`);
    assert.equal(said.raysReason !== '', Boolean(want.rays), `${said.step}: reason for no rays "${said.raysReason}"`);
    assert.deepEqual(said.size, want.provider ? [320, 180] : said.size, `${said.step}: size of the scene`);
    const picture = image(said.step), lit = picture.filter((v, i) => i % 4 === 0 && v > 40).length;
    assert(lit > 20000, `${said.step}: only ${lit} lit pixels`);
    if (want.like) {
      const other = image(want.like);
      let worst = 0;
      picture.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - other[i])); });
      assert.equal(worst, 0, `${said.step} and ${want.like} differ by ${worst} codes`);
    }
    console.log(`${said.step}: asked ${said.asked}, refused "${said.refused}", drew ${said.shadows}, rays "${said.raysReason}", ` +
      `provider ${said.provider} reason ${said.providerReason} "${said.providerDetail}"`);
  }
  console.log(`techniques: ${steps.length} steps, ${steps.filter((s) => s.refused).length} refusals and ` +
    `${Object.values(expected).filter((e) => e.like).length} equal pictures passed`);
}

const args = process.argv.slice(2);
if (args.length < 1 || args.length > 2) throw Error('Usage: node techniques.mjs [<player>] <folder>');
if (args.length === 2) await capture(...args);
check(args.at(-1));
