// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';

// A timed walk keeps its sampling checkpoints, even when it omits PNGs.
export function routeFile(file, tick, lastTick, lastOnly) {
  if (lastOnly && tick !== lastTick) return null;
  return file.replace('.png', '-' + String(tick).padStart(3, '0') + '.png');
}

export function validateRelight(report) {
  if (!Object.hasOwn(report, 'relightEnergy')) return;
  assert.equal(report.routeHz, 30, 'relightEnergy requires a walk');
  const energy = report.relightEnergy;
  assert(Number.isFinite(energy) && energy > 0 && energy <= 10000, 'Invalid relightEnergy');
}

export function routeEnergy(report, tick) {
  if (tick >= 161 && tick <= 192) return 0;
  return tick >= 193 ? report.relightEnergy ?? report.energy : report.energy;
}

// Each group starts with its reference. Keep the pre-cut comparison on
// ordinary runs, but use the settled post-cut view when the sun changed.
export function routeComparisons(report) {
  const changed = routeEnergy(report, 193) !== report.energy;
  const extra = tick => report.recoveryFrames ? [tick] : [];
  return [
    [32, 0, 1, ...extra(2), 128, 160], [47, 113], [48, 112], [49, 111],
    ...(changed ? [[96, 64], [257, 225, 226, ...extra(227), 229]] : [[96, 64, 225, 226, ...extra(227), 229, 257]]),
    [192, 161, 162, ...extra(163), 165], [224, 193, 194, ...extra(195), 197, ...(changed ? [] : [160])],
    [353, 258, 259, ...extra(260), 261, 265, 273, 281, 289, 321],
  ];
}

// Measured times and allocation counters may differ between runs.
export function captureSettings({ captures, ...run }) {
  return {
    ...run,
    captures: captures.map(({ serializedGpuMs, routeGpuMs, diffuseBytes, textureBytes, trackedBytes, ...shot }) => shot),
  };
}

// Both captures use the same light-change schedule, including the cut and turn.
// Check both recorded energy sequences before making that one exception.
export function validateRelightPair(report, baseline) {
  validateRelight(report);
  assert(!Object.hasOwn(baseline, 'relightEnergy'), 'Use an ordinary baseline without --relight-energy');
  assert(report.taa === true && !report.lastOnly && report.routeHz === 30,
    '--relight-baseline requires --taa --route without --last-only');
  assert(Number.isFinite(report.energy) && report.energy <= 10000 && report.relightEnergy < report.energy,
    'Expected a dimmer --relight-energy than the original --energy');
  function settings(run) {
    const result = captureSettings(run);
    delete result.relightEnergy;
    for (const shot of result.captures) {
      shot.route = shot.route.map(({ energy, ...frame }) => {
        assert.equal(energy, routeEnergy(run, frame.tick), 'Unexpected energy at tick ' + frame.tick);
        return frame;
      });
    }
    return result;
  }
  assert.deepEqual(settings(report), settings(baseline), 'Mismatched relight controls or sampling');
  // Equal ages alone also admit two walks that both missed the light change.
  for (const shot of report.captures) {
    const ages = new Map(shot.route.map(frame => [frame.tick, frame.historyFrames]));
    assert(ages.get(192) > 0 && ages.get(193) === 0 && ages.get(194) === 1,
      shot.file + ' expected a history reset at tick 193 and recovery at 194');
  }
}

// The player times the still first. It discards the field before the walk.
function distribution(samples, key) {
  const values = samples.map(sample => sample[key]).sort((a, b) => a - b);
  const n = values.length;
  const median = (values[Math.floor((n - 1) / 2)] + values[Math.floor(n / 2)]) / 2;
  const rank = percentage => values[Math.ceil(percentage * n / 100) - 1];
  return { mean: values.reduce((a, b) => a + b, 0) / n, median, p95: rank(95), p99: rank(99), worst: values[n - 1] };
}

function range(samples) {
  const summary = { frames: samples.length, light: distribution(samples, 'light'), total: distribution(samples, 'total') };
  // Older players only recorded light and total on the walk. Never fill gaps with zero.
  for (const key of ['scene', 'shade', 'resolve']) {
    if (!samples.some(sample => key in sample)) continue;
    if (!samples.every(sample => Number.isFinite(sample[key]) && sample[key] >= 0))
      throw new Error('Invalid or missing GPU timestamp for ' + key);
    summary[key] = distribution(samples, key);
  }
  return summary;
}

// Use only after the checker has validated timestamps and frame counts.
export function timingSummary({ serializedGpuMs, routeGpuMs }) {
  const result = { still: range(serializedGpuMs) };
  if (routeGpuMs?.length) {
    result.fullWalk = range(routeGpuMs);
    result.worstTick = routeGpuMs.findIndex(sample => sample.total === result.fullWalk.total.worst);
    result.firstDraw = routeGpuMs[0];
    result.remainingWalk = range(routeGpuMs.slice(1));
  }
  return result;
}
