// SPDX-License-Identifier: MIT
// check.mjs --scroll: compare cached shadows against a fresh redraw of all mapped pages
// in the exact same frame across all scenarios in scroll.hpp, checking residency/detail parity, timeouts,
// non-empty required scenario coverage, and (on Windows) the missing page-ps.dxil setup check.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { PNG } from 'pngjs';

// The two capture jobs are independent. Validate the complete combined set once.
export async function captureScroll(serve, player, out, half) {
  mkdirSync(out);
  const { browser, open, close } = await serve(player);
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
    await open(page, '?scroll');
    console.log('scroll', JSON.stringify(await page.evaluate(() => window.ready)));
    const state = () => page.evaluate(() => JSON.parse(window.shotLog()));
    const { shots } = await state();
    const middle = 2 * Math.floor(shots.length / 4);
    const first = half === 1 ? middle : 0, end = half === 0 ? middle : shots.length;
    for (let i = first; i < end; ++i) {
      await page.evaluate((shot) => window.draw(shot), i);
      writeFileSync(join(out, shots[i] + '.png'), await page.locator('#view').screenshot());
    }
    const { pairs } = await state();
    writeFileSync(join(out, 'scroll.json'), JSON.stringify({ shots: shots.slice(first, end), pairs: pairs.slice(first / 2, end / 2) }));
  } finally {
    await close();
  }
}

const REQUIRED_CASES = [
  'slow-pan',
  'quick-turn',
  'up-down',
  'cut-step',
  'cut-settled',
  'fov-wide',
  'fov-narrow',
  'zoom-in',
  'zoom-out',
  'sun-tilt',
  'sun-drift',
  'appear-step',
  'appear-settled',
  'disappear-step',
  'disappear-settled',
  'move-inside-active',
  'move-inside-stop',
  'move-edge-active',
  'move-edge-stop',
  'thin-fence',
  'cutout-leaves',
  'stream-move',
  'stream-offcam',
  'resize-small',
  'resize-back',
  'page-size-256',
  'page-size-512',
  'cluster-detail',
  'cluster-off',
  'max-pool',
  'fog-mover-step',
  'fog-mover-end',
  'moving-shadows-in',
  'moving-shadows-out',
  'moving-shadows-reenter',
  'corner-90-min',
];

// Exact match is required for every case except cutout-leaves, where dense sub-texel leaf
// triangles in the clustered crown can cross a 1/256-texel subpixel snap boundary under a
// 1-ULP IEEE-754 float32 translation-binade shift of M[3].xy on both D3D12 and WebGPU.
const ROUNDING_LIMITS = {
  'cutout-leaves': { maxPixels: 4, maxCode: 2 },
};

export function checkScroll(dir) {
  const report = JSON.parse(readFileSync(join(dir, 'scroll.json'), 'utf8'));
  const { pairs, missingShader } = report;
  assert(Array.isArray(pairs) && pairs.length > 0, 'scroll.json has an empty pairs list');

  const seen = new Set(pairs.map((p) => p.name));
  const missing = REQUIRED_CASES.filter((name) => !seen.has(name));
  assert.equal(missing.length, 0, `Missing required scroll scenarios: ${missing.join(', ')}`);

  const failures = [];
  const warm = pairs.filter(({ scrollState, wholeState }) =>
    scrollState?.sunTiles && wholeState?.sunTiles && scrollState.shadowHits > 0);
  console.log('Warm sun cache pairs', warm.map(({ name }) => name).join(', '));
  if (!warm.length) failures.push('No pair exercised cached sun tiles beside a full redraw');
  for (const pair of pairs) {
    const { name, scroll, whole, usesClusters, timedOut, scrollState, wholeState } = pair;
    if (scrollState?.sunTiles !== wholeState?.sunTiles) failures.push(`${name}: different sun projections`);
    if (name.startsWith('stream-') && (scrollState?.sunBlend !== 1 || wholeState?.sunBlend !== 1))
      failures.push(name + ' requires fully blended sun tiles on both frames');
    if (timedOut) failures.push(`${name}: timed out before settling`);
    if (!scrollState?.captured || !wholeState?.captured) failures.push(`${name}: missing frame state snapshot`);
    if (!wholeState?.shadowUpdates || wholeState.shadowHits)
      failures.push(`${name}: expected a complete redraw on the reference side`);
    if (usesClusters && scrollState && wholeState) {
      if (scrollState.waiting !== 0 || wholeState.waiting !== 0)
        failures.push(`${name}: incomplete residency (waiting scroll=${scrollState.waiting}, whole=${wholeState.waiting})`);
      if (scrollState.failed !== 0 || wholeState.failed !== 0)
        failures.push(`${name}: failed page reads (scroll=${scrollState.failed}, whole=${wholeState.failed})`);
      if (!(scrollState.used > 0) || scrollState.used !== wholeState.used)
        failures.push(`${name}: residency mismatch (used scroll=${scrollState.used}, whole=${wholeState.used})`);
      if (scrollState.coarser !== wholeState.coarser || scrollState.coarserShadows !== wholeState.coarserShadows)
        failures.push(
          `${name}: detail mismatch (coarser ${scrollState.coarser}/${wholeState.coarser}, shadows ${scrollState.coarserShadows}/${wholeState.coarserShadows})`,
        );
      if (name === 'stream-offcam' && scrollState.draws !== 0)
        failures.push(`${name}: expected 0 in-view cluster draws, got ${scrollState.draws}`);
    }

    const a = PNG.sync.read(readFileSync(join(dir, `${scroll}.png`)));
    const b = PNG.sync.read(readFileSync(join(dir, `${whole}.png`)));
    assert.deepEqual([a.width, a.height], [b.width, b.height], `${name}: image size mismatch`);
    let diffPixels = 0, bigPixels = 0, maxDiff = 0;
    for (let i = 0; i < a.data.length; i += 4) {
      const d = Math.max(
        Math.abs(a.data[i] - b.data[i]),
        Math.abs(a.data[i + 1] - b.data[i + 1]),
        Math.abs(a.data[i + 2] - b.data[i + 2]),
      );
      if (d > 0) ++diffPixels;
      if (d > 2) ++bigPixels;
      if (d > maxDiff) maxDiff = d;
    }
    const pct = (100 * diffPixels) / (a.width * a.height);
    const limit = ROUNDING_LIMITS[name];
    const extra = usesClusters && scrollState ? ` used=${scrollState.used}` : '';
    const note = limit ? ` [limit <=${limit.maxPixels}px, <=${limit.maxCode}]` : '';
    console.log(`${name.padEnd(24)} diff=${String(diffPixels).padStart(7)} (${pct.toFixed(4)}%) >2=${bigPixels} max=${maxDiff}${extra}${note}`);
    if (limit) {
      if (diffPixels > limit.maxPixels || maxDiff > limit.maxCode)
        failures.push(`${name}: ${diffPixels} pixels differ vs whole redraw (max=${maxDiff}, >2=${bigPixels}; rounding limit <=${limit.maxPixels}px, <=${limit.maxCode})`);
    } else if (diffPixels > 0) {
      failures.push(`${name}: ${diffPixels} pixels differ vs whole redraw (max=${maxDiff}, >2=${bigPixels})`);
    }
  }

  if (missingShader) {
    console.log(`missing-shader (Win)     passed=${missingShader.passed} recovered=${missingShader.recovered} diag=${missingShader.diagnostic}`);
    if (!missingShader.passed || !missingShader.recovered)
      failures.push(`missing-shader: expected named page-ps error and recovery (${missingShader.diagnostic})`);
  }

  assert.equal(failures.length, 0, `\n${failures.join('\n')}`);
  console.log(`scroll: ${pairs.length} pairs passed (0 diff; cutout-leaves <=4px/<=2 float32 rounding)${missingShader ? ' + missing-shader check passed' : ''}`);
}
