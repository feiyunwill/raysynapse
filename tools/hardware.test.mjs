// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

for (const api of ['native', 'web', 'programs']) {
  test('Offscreen ' + api + ' verifier rejects false evidence without a GPU', () => {
    const script = fileURLToPath(new URL('./staging/hardware/check-' + api + '.mjs', import.meta.url));
    const result = spawnSync(process.execPath, [script, '--self-test'], { encoding: 'utf8', timeout: 15_000 });
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, /Passed synthetic hardware/);
  });
}
