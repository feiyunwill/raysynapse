// SPDX-License-Identifier: MIT
// Read-only checks on a completed run. The player receives only CPU requests or invalid inputs.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync, realpathSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { PNG } from 'pngjs';
import {
  captureSettings, routeComparisons, routeEnergy, routeFile, timingSummary, validateRelight, validateRelightPair,
} from './timing.mjs';

const usage = 'node examples/sponza-gi/check.mjs PLAYER INPUT.pack CAPTURE_DIR [--identical BASELINE_DIR | --relight-baseline BASELINE_DIR]';

function compare(a, b, name) {
  let changedPixels = 0, overEightPixels = 0, absolute = 0, peak = 0;
  for (let i = 0; i < a.length; i += 4) {
    let worst = 0;
    for (let c = 0; c < 3; c++) {
      const delta = Math.abs(b[i + c] - a[i + c]);
      absolute += delta;
      worst = Math.max(worst, delta);
    }
    peak = Math.max(peak, worst);
    if (worst) changedPixels++;
    if (worst > 8) overEightPixels++;
  }
  if (name) assert(changedPixels > 0, name + ' did not change RGB values');
  return { changedPixels, overEightPixels, meanAbsoluteRGB8: absolute / (3 * a.length / 4), peakRGB8: peak };
}

function pixels(dir, file, { width, height }) {
  const data = readFileSync(join(dir, file));
  assert.equal(data.readUInt32BE(16), width);
  assert.equal(data.readUInt32BE(20), height);
  const png = PNG.sync.read(data);
  assert.equal(png.data.length, width * height * 4);
  return png.data;
}

function validateTimes(shot, report) {
  assert.equal(shot.serializedGpuMs?.length ?? 0, report.timings);
  for (const sample of shot.serializedGpuMs ?? []) {
    for (const key of ['light', 'scene', 'resolve', 'total'])
      assert(Number.isFinite(sample[key]) && sample[key] >= 0, 'Invalid GPU timestamp for ' + key);
    assert(sample.total > 0);
  }
  if (!report.routeHz) return;
  assert.equal(shot.routeGpuMs?.length ?? 0, report.timings ? shot.route.at(-1).tick + 1 : 0);
  for (const { light, total } of shot.routeGpuMs ?? [])
    assert(Number.isFinite(light) && light >= 0 && Number.isFinite(total) && total > 0 && light <= total);
}

function gradeRoute(dir, report, shot) {
  const { route } = shot;
  const { eye, target } = report;
  const ticks = [0, 1, 32, 47, 48, 49, 64, 96, 111, 112, 113, 128, 160,
    161, 162, 165, 192, 193, 194, 197, 224, 225, 226, 229, 257, 258, 259, 261, 265, 273, 281, 289, 321, 353];
  if (report.recoveryFrames) {
    assert(!report.lastOnly && report.taa, 'Recovery needs a captured temporal route');
    ticks.push(2, 163, 195, 227, 260);
    ticks.sort((a, b) => a - b);
  }
  const sun = report.sun.map(v => v / Math.hypot(...report.sun));
  const [x, y, z] = sun;
  const turned = Math.abs(Math.fround(y)) > Math.fround(0.98) ? [x, -z, y] : [-x, y, -z];
  assert.deepEqual(route.map(f => f.tick), ticks);
  const at = new Map(route.map(f => [f.tick, f]));
  const delta = [target[0] - eye[0], 0, target[2] - eye[2]];
  const scale = Math.min(0.5, 1.6 / Math.max(Math.abs(delta[0]), Math.abs(delta[2])));
  assert([0, 2].some(i => Math.abs(at.get(64).cell[i] - at.get(0).cell[i]) >= 2),
    'Walk must cross two probe cells');
  for (const f of route) {
    const { tick } = f;
    assert.equal(f.file, routeFile(shot.file, tick, ticks.at(-1), report.lastOnly), 'Capture at tick ' + tick);
    assert.equal(f.energy, routeEnergy(report, tick));
    assert.equal(f.cut, tick === 225);
    assert.equal(typeof f.recovering, 'boolean');
    assert(Number.isInteger(f.historyFrames) && f.historyFrames >= 0);
    if (f.cut || !tick || !report.taa) assert.equal(f.historyFrames, 0);
    if (report.recoverEdges) {
      const percent = f.historyFrames < 2 ? 100 : report.renderPercent;
      assert.equal(f.sceneWidth, Math.ceil(report.width * percent / 100));
      assert.equal(f.sceneHeight, Math.ceil(report.height * percent / 100));
    }
    if (report.renderPercent !== undefined) assert.equal(f.sampling, shot.sampling, f.file + ' sampling changed');
    if (report.taa) assert(['stock', 'shared', 'supersampled'].includes(f.sampling));
    else assert.equal(f.sampling, 'single');
    const fraction = tick >= 225 ? 1 : Math.max(0, Math.min(1, (tick - 32) / 32, (128 - tick) / 32));
    for (let i = 0; i < 3; ++i) {
      assert(Math.abs(f.direction[i] - (tick < 258 ? sun : turned)[i]) < 0.00001, f.file + ' sun');
      const expected = eye[i] + delta[i] * scale * fraction;
      assert(Math.abs(f.eye[i] - expected) < 0.00001 + Math.abs(expected) * 0.0000003, f.file + ' pose');
      assert(Number.isInteger(f.cell[i]) && Math.abs(f.eye[i] - 0.75 * (f.cell[i] + [0.37, 0.31, 0.43][i])) <= 0.377, f.file + ' cell');
    }
  }
  if (report.lastOnly) {
    const final = route.at(-1);
    pixels(dir, final.file, report);
    return { lastOnly: true, finalTick: final.tick, file: final.file };
  }
  // Compare only like poses under the same light. Zero differences are valid during recovery.
  // The initial route pose is also the still pose. Vary --warmup to
  // check a stationary site at a different phase of its 256-ray sweep.
  const differences = {
    coldVsStill: compare(pixels(dir, at.get(0).file, report), pixels(dir, shot.file, report)),
  };
  for (const [reference, ...others] of routeComparisons(report)) {
    const frame = at.get(reference);
    const baseline = pixels(dir, frame.file, report);
    for (const tick of others) {
      const sample = at.get(tick);
      assert.deepEqual(sample.eye, frame.eye);
      assert.deepEqual(sample.direction, frame.direction);
      assert.equal(sample.energy, frame.energy);
      differences[tick + 'vs' + reference] = compare(pixels(dir, sample.file, report), baseline);
    }
  }
  return differences;
}

// Compare the same camera, effective history and lighting modes. Timing and
// allocation counters can change when optimising a pass. Check every saved
// frame, including the first after a cut, even if the still already matches.
function identical(dir, report, baseline) {
  const other = realpathSync(baseline);
  assert.notEqual(other, dir, 'Use a separate capture for --identical');
  const previous = JSON.parse(readFileSync(join(other, 'report.json'), 'utf8'));
  assert.deepEqual(captureSettings(report), captureSettings(previous), 'Mismatched controls or sampling in ' + other);
  let count = 0;
  for (const shot of report.captures) {
    for (const { file } of [shot, ...(shot.route ?? [])]) {
      if (report.lastOnly && file === null) continue;
      const current = pixels(dir, file, report);
      const reference = pixels(other, file, report);
      assert(current.equals(reference), file + ' differs from ' + other);
      ++count;
    }
  }
  return count;
}

// Require the original still and all saved checkpoints through the dark interval
// to match exactly. After restoration, count actual RGB changes in each mode.
export function compareRelight(dir, report, baseline) {
  const other = realpathSync(baseline);
  assert.notEqual(other, dir, 'Use a separate capture for --relight-baseline');
  const previous = JSON.parse(readFileSync(join(other, 'report.json'), 'utf8'));
  validateRelightPair(report, previous);
  assert.match(readFileSync(join(other, 'CREDITS.md'), 'utf8'), /Sponza Addon Package Crew/);
  const result = {
    energy: report.energy, relightEnergy: report.relightEnergy,
    identicalThrough192: 0, afterSwitch: 0, changedAfterSwitch: 0, modes: {},
  };
  for (const shot of previous.captures) {
    validateTimes(shot, previous);
    if (previous.timings) timingSummary(shot);
    const mode = { identicalThrough192: 0, afterSwitch: 0, changedAfterSwitch: 0, differences: {} };
    result.modes[shot.file] = mode;
    for (const { file, tick } of [shot, ...shot.route]) {
      const current = pixels(dir, file, report);
      const reference = pixels(other, file, previous);
      if (tick === undefined || tick <= 192) {
        assert(current.equals(reference), file + ' differs before relighting');
        ++mode.identicalThrough192;
      } else {
        ++mode.afterSwitch;
        const stats = compare(current, reference);
        if (stats.changedPixels) ++mode.changedAfterSwitch;
        if ([193, 194, 197, 224].includes(tick)) mode.differences[tick] = stats;
      }
    }
    assert(Object.values(mode.differences).some(v => v.changedPixels > 0),
      shot.file + ' did not change RGB after relighting');
    result.identicalThrough192 += mode.identicalThrough192;
    result.afterSwitch += mode.afterSwitch;
    result.changedAfterSwitch += mode.changedAfterSwitch;
  }
  return result;
}

function check(args) {
  if (args.length === 1 && args[0] === '--help') return console.log(usage);
  assert(args.length === 3 || (args.length === 5 && ['--identical', '--relight-baseline'].includes(args[3])), usage);
  const [player, pack, dir] = args.slice(0, 3).map(path => realpathSync(path));
  const file = join(dir, 'report.json');
  const report = JSON.parse(readFileSync(file, 'utf8'));
  validateRelight(report);
  assert.match(readFileSync(join(dir, 'CREDITS.md'), 'utf8'), /Sponza Addon Package Crew/);
  assert.equal(report.bulbMaterials, 1, 'Expected one light_bulb material in the Intel scene');
  const invoke = (args, failure) => {
    const { error, status, stdout, stderr } = spawnSync(player, args, {
      encoding: 'utf8', windowsHide: true, timeout: 120_000,
    });
    if (error) throw error;
    assert.equal(status, failure ? 1 : 0, args.join(' ') + '\n' + stderr);
    if (failure) assert.match(stderr, failure);
    return stdout;
  };
  assert.match(invoke(['--help']), /--inspect/);
  const scene = JSON.parse(invoke(['--inspect', pack]));
  assert.deepEqual(scene, report.scene, 'The inspected pack and the capture have different scene statistics');
  for (const key of ['draws', 'triangles', 'textures', 'materialsWithNormalMaps'])
    assert(scene[key] > 0, 'Expected a textured scene with normal maps. Check ' + key);

  // The existing directory also protects against accidental rendering if option validation regresses.
  invoke(['--inspect', file], /scene pack/i);
  invoke([pack, dir], /fresh output directory/);
  invoke([pack, dir, '--width', '4097'], /--width expects/);
  invoke([pack, dir, '--warmup', '401'], /--warmup expects/);
  if (report.renderPercent !== undefined) {
    invoke([pack, dir, '--taa', '--render-percent', '68'], /--render-percent expects/);
    invoke([pack, dir, '--render-percent', '67'], /require --taa/);
    invoke([pack, dir, '--output-history'], /require --taa/);
    if (report.recoverEdges)
      invoke([pack, dir, '--taa', '--output-history', '--recover-edges'], /--recover-edges requires/);
    assert([50, 67, 100].includes(report.renderPercent));
    assert.equal(typeof report.outputHistory, 'boolean');
    assert(report.taa || (report.renderPercent === 100 && !report.outputHistory));
  }
  invoke([pack, dir, '--timings', '241'], /--timings expects/);
  invoke([pack, dir, '--exposure', 'NaN'], /--exposure expects/);
  if ('relightEnergy' in report) {
    for (const value of ['0', '-1', '10001', 'NaN'])
      invoke([pack, dir, '--route', '--taa', '--relight-energy', value], /--relight-energy expects/);
    invoke([pack, dir, '--taa', '--relight-energy', '1'], /--relight-energy requires --route/);
  }
  for (const value of ['0.49', '2.01', 'NaN'])
    invoke([pack, dir, '--contrast', value], /--contrast expects/);
  if ('filmic' in report || 'contrast' in report) {
    assert.equal(typeof report.filmic, 'boolean');
    assert(Number.isFinite(report.contrast) && report.contrast >= 0.5 && report.contrast <= 2);
  }
  if ('luminanceShoulder' in report) {
    assert.equal(typeof report.luminanceShoulder, 'boolean');
    if (report.luminanceShoulder) assert.equal(report.filmic, true);
  }
  invoke([pack, dir, '--sun', '0', '0', '0'], /nonzero --sun/);
  invoke([pack, dir, '--eye', '1', '0', '1', '--target', '1', '3', '1'], /--eye and --target/);

  if (report.recoveryFrames !== undefined) {
    assert.equal(report.recoveryFrames, true);
    assert.equal(report.routeHz, 30);
    assert(report.captures.some(c => c.file === 'contact.png'));
    invoke([pack, dir, '--recovery-frames'], /--recovery-frames requires/);
    invoke([pack, dir, '--route', '--taa', '--contact', '--last-only', '--recovery-frames'], /--recovery-frames requires/);
  }
  if (report.lastOnly !== undefined) {
    assert.equal(report.lastOnly, true);
    assert(report.timings && report.routeHz, 'Expected a timed walk with --last-only');
    invoke([pack, dir, '--route', '--last-only'], /--last-only requires/);
    invoke([pack, dir, '--timings', '1', '--last-only'], /--last-only requires/);
  }
  const { width, height, captures, adapter } = report;
  if (report.routeHz !== undefined) {
    assert.equal(report.routeHz, 30);
    assert(width * height <= 1920 * 1080);
    invoke([pack, dir, '--route', '--width', '1920', '--height', '1081'], /--route accepts/);
    invoke([pack, dir, '--route', '--eye', '0', '1', '0', '--target', '0', '1', '0.1'], /farther --target/);
  }
  assert.equal(report.backend, 'D3D12');
  assert(typeof adapter === 'string' && adapter.trim() && !/WARP|Basic Render Driver/i.test(adapter),
    'Expected a hardware capture');
  for (const size of [width, height]) assert(Number.isInteger(size) && size >= 64 && size <= 4096);
  assert(Number.isInteger(report.timings) && report.timings >= 0 && report.timings <= 240);
  assert(Array.isArray(captures) && [2, 3].includes(captures.length));
  const names = ['off.png', 'probes.png', 'contact.png'];
  const images = captures.map((shot, i) => {
    assert.equal(shot.file, names[i]);
    if (report.renderPercent !== undefined) {
      if (report.recoverEdges) {
        assert(report.outputHistory && report.taa && report.renderPercent === 67);
        assert(Number.isInteger(shot.historyFrames) && shot.historyFrames >= 0);
      }
      const percent = report.recoverEdges && shot.historyFrames < 2 ? 100 : report.renderPercent;
      assert.equal(shot.sceneWidth, Math.ceil(width * percent / 100));
      assert.equal(shot.sceneHeight, Math.ceil(height * percent / 100));
      if (report.outputHistory) assert.equal(shot.sampling, 'shared');
      if (report.renderPercent < 100) assert(['shared', 'supersampled'].includes(shot.sampling));
    }
    if (report.taa) assert(['stock', 'shared', 'supersampled'].includes(shot.sampling));
    else if (report.taa !== undefined) assert.equal(shot.sampling, 'single');
    if (i === 0) assert.equal(shot.diffuseLight, 'off');
    else {
      assert(shot.diffuseLight === 'probes' || (report.preferHardware && shot.diffuseLight === 'hardwareProbes'));
      assert(shot.diffuseBytes > 0);
    }
    assert.equal(typeof shot.diffuseLimited, 'boolean');
    assert.equal(typeof shot.lightPoints.probes, 'boolean');
    assert.equal(shot.occlusionTraced, i === 2);
    assert.equal(Array.isArray(shot.route), report.routeHz !== undefined);
    validateTimes(shot, report);
    const data = pixels(dir, shot.file, report);
    assert(data.some((value, j) => j % 4 !== 3 && value !== data[j % 4]), shot.file + ' is flat');
    return data;
  });
  const result = {
    adapter, width, height, technique: captures[1].diffuseLight,
    limited: captures.some(shot => shot.diffuseLimited),
    probesVsOff: compare(images[0], images[1], 'Probe light'),
  };
  if (images.length === 3) result.contactVsProbes = compare(images[1], images[2], 'Traced contact');
  if (report.routeHz !== undefined)
    result.route = Object.fromEntries(captures.map(shot => [shot.file, gradeRoute(dir, report, shot)]));
  if (report.timings)
    result.gpuMs = Object.fromEntries(captures.map(shot => [shot.file, timingSummary(shot)]));
  if (args[3] === '--identical') result.identicalImages = identical(dir, report, args[4]);
  if (args[3] === '--relight-baseline') result.relight = compareRelight(dir, report, args[4]);
  console.log(JSON.stringify(result, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    check(process.argv.slice(2));
  } catch (error) {
    console.error('sponza-gi check failed:', error.message);
    process.exitCode = 1;
  }
}
