// SPDX-License-Identifier: MIT
// A timed walk keeps its sampling checkpoints, even when it omits PNGs.
export function routeFile(file, tick, lastTick, lastOnly) {
  if (lastOnly && tick !== lastTick) return null;
  return file.replace('.png', '-' + String(tick).padStart(3, '0') + '.png');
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
