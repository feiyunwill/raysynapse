// SPDX-License-Identifier: MIT
// The player times the still first. It discards the field before the walk.
function distribution(samples, key) {
  const values = samples.map(sample => sample[key]).sort((a, b) => a - b);
  const n = values.length;
  const median = (values[Math.floor((n - 1) / 2)] + values[Math.floor(n / 2)]) / 2;
  const rank = percentage => values[Math.ceil(percentage * n / 100) - 1];
  return { mean: values.reduce((a, b) => a + b, 0) / n, median, p95: rank(95), p99: rank(99), worst: values[n - 1] };
}

function range(samples) {
  return { frames: samples.length, light: distribution(samples, 'light'), total: distribution(samples, 'total') };
}

// Use only after the checker has validated timestamps and frame counts.
export function timingSummary({ serializedGpuMs, routeGpuMs }) {
  const result = { still: range(serializedGpuMs) };
  if (routeGpuMs?.length) {
    result.firstDraw = routeGpuMs[0];
    result.remainingWalk = range(routeGpuMs.slice(1));
  }
  return result;
}
