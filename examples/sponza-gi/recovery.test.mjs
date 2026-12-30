// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import test from 'node:test';
import { compareRecovery } from './recovery.mjs';
import { routeComparisons } from './timing.mjs';

const series = (...samples) => samples.map(value => Float32Array.of(value));

test('A repair that moves the drop to the next frame fails both the step and delay checks', () => {
  const off = series(13, 211, 19, 20);
  const on = series(13, 211, 207, 20);
  const native = series(13, 211, 207, 203);
  assert.deepEqual(compareRecovery(off, on, native), {
    removed: 1, introduced: 0, stillWrongNext: 1, worsenedNext: 0, delayed: 1, stepsRemoved: 1, stepsAdded: 1,
    worstDelayed: { index: 0, jump: 187 },
  });
  assert.deepEqual(compareRecovery(off, native, native), {
    removed: 1, introduced: 0, stillWrongNext: 0, worsenedNext: 0, delayed: 0, stepsRemoved: 1, stepsAdded: 0, worstDelayed: null,
  });
});

test('A real native change, threshold ties and unchanged candidates do not invent a regression', () => {
  const moving = series(0, 100, 50, 0);
  const settled = series(0, 100, 100, 100);
  assert.equal(compareRecovery(settled, moving, moving).introduced, 0);
  const atLimit = compareRecovery(settled, series(0, 100, 84, 100), settled);
  assert.equal(atLimit.introduced + atLimit.stepsAdded, 0);
  assert.equal(compareRecovery(moving, moving, settled).delayed, 0);
  assert.equal(compareRecovery(settled, moving, settled).introduced, 1);
});

test('Step detector works at startup even when no previous frame exists', () => {
  const flat = series(30, 30, 30, 30);
  const result = compareRecovery(flat, series(30, 30, 60, 30), flat);
  assert.equal(result.introduced, 0);
  assert.equal(result.stepsAdded, 2);
  assert.throws(() => compareRecovery([], flat, flat), /four-frame/);
  assert.throws(() => compareRecovery(flat, [[], [], [], []], flat), /matched/);
});

test('The endpoint can acquire an error while the reference moves or both steps stay small', () => {
  const steady = series(10, 10, 10, 10);
  assert.equal(compareRecovery(steady, series(10, 10, 25, 40), steady).worsenedNext, 1);
  assert.equal(compareRecovery(series(10, 50, 10, 16), series(10, 10, 10, 70), series(10, 10, 10, 16)).worsenedNext, 1);
});

test('Only the recovery option adds third samples to the stationary comparisons', () => {
  for (const relightEnergy of [8, 4]) {
    const run = { energy: 8, relightEnergy };
    const earlier = routeComparisons(run);
    const recovery = routeComparisons({ ...run, recoveryFrames: true });
    const extra = [2, 163, 195, 227, 260];
    assert.deepEqual(recovery.map(row => row.filter(t => !extra.includes(t))), earlier);
    for (const tick of extra) {
      assert(recovery.some(row => row.includes(tick) && row.includes(tick - 1) && row.includes(tick - 2)));
    }
  }
});
