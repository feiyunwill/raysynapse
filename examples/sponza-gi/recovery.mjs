// SPDX-License-Identifier: MIT
// Track the frame after a correction. A flat reversal count can hide a delayed jump.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readFrame } from './reference.mjs';
import { captureSettings, routeEnergy, routeFile } from './timing.mjs';

const usage = 'node examples/sponza-gi/recovery.mjs BASELINE_DIR CANDIDATE_DIR NATIVE_DIR [--json]';
const resets = [0, 161, 193, 225, 258];
const peak = (a, b, c) => (b - a) * (b - c) > 0 ? Math.min(Math.abs(b - a), Math.abs(b - c)) : 0;

export function compareRecovery(before, after, native) {
  const count = before[0]?.length;
  assert(count && [before, after, native].every(frames =>
    frames.length === 4 && frames.every(frame => frame.length === count)), 'Need three matched four-frame windows');
  const result = { removed: 0, introduced: 0, stillWrongNext: 0, worsenedNext: 0, delayed: 0,
    stepsRemoved: 0, stepsAdded: 0, worstDelayed: null };
  for (let i = 0; i < count; i++) {
    // At startup the synthetic predecessor equals the first observation.
    const calm = peak(native[0][i], native[1][i], native[2][i]) <= 4;
    const was = calm && peak(before[0][i], before[1][i], before[2][i]) > 16;
    const now = calm && peak(after[0][i], after[1][i], after[2][i]) > 16;
    // The following frame can diverge even on a real lighting change or two small steps.
    const reference = native[3][i];
    const nextError = Math.abs(after[3][i] - reference);
    const oldError = Math.abs(before[3][i] - reference);
    if (nextError > 16 && (oldError <= 16 || nextError - oldError > 16)) result.worsenedNext++;
    const removed = was && !now;
    if (removed) {
      result.removed++;
      if (nextError > 16) result.stillWrongNext++;
    }
    if (!was && now) result.introduced++;
    for (let k = 2; k <= 3; k++) {
      if (Math.abs(native[k][i] - native[k - 1][i]) > 4) continue;
      const a = Math.abs(before[k][i] - before[k - 1][i]);
      const b = Math.abs(after[k][i] - after[k - 1][i]);
      if (a > 16 && b <= 16) result.stepsRemoved++;
      if (a <= 16 && b > 16) {
        result.stepsAdded++;
        if (k === 3 && removed) {
          result.delayed++;
          if (b > (result.worstDelayed?.jump ?? 0)) result.worstDelayed = { index: i, jump: b };
        }
      }
    }
  }
  return result;
}

function readRun(dir) {
  const run = JSON.parse(readFileSync(join(dir, 'report.json')));
  assert(run.taa === true && run.recoveryFrames === true && !run.lastOnly && run.routeHz === 30,
    dir + ' requires --route --taa --contact --recovery-frames without --last-only');
  assert(Number.isInteger(run.width) && run.width > 0 && run.width <= 1920 &&
    Number.isInteger(run.height) && run.height > 0 && run.height <= 1080, 'Invalid walk dimensions');
  const shots = run.captures.filter(c => c.file === 'contact.png');
  assert(shots.length === 1 && shots[0].occlusionTraced === true && ['probes', 'hardwareProbes'].includes(shots[0].diffuseLight),
    'Missing traced contact in ' + dir);
  const frames = new Map(shots[0].route.map(f => [f.tick, f]));
  assert.equal(frames.size, shots[0].route.length, 'Duplicate ticks');
  return { dir, run, frames, shot: shots[0] };
}

function luma({ dir, run, frames, shot }, tick, reference) {
  const frame = frames.get(tick);
  assert(frame, dir + ' missing tick ' + tick);
  const file = routeFile(shot.file, tick, 353, false);
  assert.equal(frame.file, file, 'Missing image at tick ' + tick);
  assert.equal(frame.energy, routeEnergy(run, tick));
  assert.equal(frame.cut, tick === 225);
  assert.equal(frame.sampling, shot.sampling);
  assert.deepEqual(frame.eye, reference.eye, 'Mismatched camera at ' + tick);
  assert.deepEqual(frame.direction, reference.direction, 'Mismatched sun at ' + tick);
  assert.equal(frame.historyFrames, reference.historyFrames, 'Mismatched history at ' + tick);
  assert.equal(frame.recovering, false, 'Unexpected recovery state at ' + tick);
  if (run.recoverEdges) {
    const scale = frame.historyFrames < 2 ? 100 : run.renderPercent;
    assert.equal(frame.sceneWidth, Math.ceil(run.width * scale / 100));
    assert.equal(frame.sceneHeight, Math.ceil(run.height * scale / 100));
  } else if (frame.sceneWidth !== undefined || frame.sceneHeight !== undefined) {
    assert.equal(frame.sceneWidth, run.width);
    assert.equal(frame.sceneHeight, run.height);
  }
  const { data } = readFrame(join(dir, file), run);
  const y = new Float32Array(run.width * run.height);
  for (let i = 0; i < y.length; i++) y[i] = .2126 * data[i * 4] + .7152 * data[i * 4 + 1] + .0722 * data[i * 4 + 2];
  return y;
}

export function recoveryReport(baseDir, candidateDir, nativeDir) {
  const runs = [baseDir, candidateDir, nativeDir].map(readRun);
  const [base, candidate, native] = runs;
  assert.deepEqual(captureSettings(base.run), captureSettings(candidate.run), 'Baseline and candidate settings differ');
  assert(base.run.recoverEdges === true && base.run.renderPercent === 67 && base.run.outputHistory === true &&
    base.shot.sampling === 'shared' && base.shot.sceneWidth === Math.ceil(base.run.width * .67) &&
    base.shot.sceneHeight === Math.ceil(base.run.height * .67), 'Need 67% shared history with --recover-edges');
  assert(native.run.renderPercent === 100 && native.run.outputHistory === false && !native.run.recoverEdges &&
    native.shot.sampling === 'supersampled' &&
    native.shot.sceneWidth === native.run.width && native.shot.sceneHeight === native.run.height, 'Need native supersampled history');
  function common({ run, shot }) {
    const { captures, renderPercent, recoverEdges, outputHistory, ...settings } = run;
    return { settings, light: shot.diffuseLight, limited: shot.diffuseLimited };
  }
  assert.deepEqual(common(base), common(native), 'Native scene, probe mode or settings differ');
  const { width, height } = base.run;
  const windows = resets.map(tick => {
    const inputs = runs.map(run => {
      const window = [];
      for (let t = Math.max(0, tick - 1); t <= tick + 2; t++) {
        const sample = native.frames.get(t);
        assert(sample, 'Native capture missing tick ' + t);
        if (t >= tick) assert.equal(sample.historyFrames, t - tick, 'Unexpected history age at ' + t);
        window.push(luma(run, t, sample));
      }
      if (!tick) window.unshift(window[0]);
      return window;
    });
    const row = compareRecovery(...inputs);
    if (row.worstDelayed) {
      const { index, jump } = row.worstDelayed;
      row.worstDelayed = { x: index % width, y: Math.floor(index / width), jump };
    }
    return { tick, ...row };
  });
  const regression = windows.some(row => row.introduced || row.delayed || row.stepsAdded || row.worsenedNext);
  return { width, height, windows, regression };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const args = process.argv.slice(2);
    const json = args.at(-1) === '--json';
    if (json) args.pop();
    if (args.length === 1 && args[0] === '--help') console.log(usage);
    else {
      if (args.length !== 3) throw new Error(usage);
      const report = recoveryReport(...args);
      if (json) console.log(JSON.stringify(report, null, 2));
      else console.table(report.windows);
      if (report.regression) {
        console.error('New jumps or increased error. Inspect the reset and both following frames before accepting a change.');
        process.exitCode = 2;
      }
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
