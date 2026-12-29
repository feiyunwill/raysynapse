// SPDX-License-Identifier: MIT
// node --test tools/shader-includes.test.mjs. No GPU or SDK is needed.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';

const compiler = fileURLToPath(new URL('../engine/device/compile.cmake', import.meta.url)).replaceAll('\\', '/');
const available = ['cmake', 'ninja', 'slangc'].every(tool =>
  !spawnSync(tool, [tool === 'slangc' ? '-version' : '--version']).error);

test('native Ninja rebuilds only shaders using a changed include', {skip: !available}, () => {
  const root = mkdtempSync(join(tmpdir(), 'shader include '));
  const run = (...args) => {
    const result = spawnSync('cmake', args, {cwd: root, encoding: 'utf8'});
    assert.equal(result.status, 0, result.stdout + result.stderr);
  };
  try {
    writeFileSync(join(root, 'CMakeLists.txt'), `cmake_minimum_required(VERSION 3.28)
project(Rebuild NONE)
include("${compiler}")
foreach(name IN ITEMS constant included)
    engine_shader(output "\${CMAKE_CURRENT_BINARY_DIR}/shaders" "\${name}"
        "\${CMAKE_CURRENT_SOURCE_DIR}/\${name}.slang" fragmentMain fragment)
    add_custom_target(\${name} ALL DEPENDS "\${output}")
endforeach()
`);
    writeFileSync(join(root, 'constant.slang'), 'float4 fragmentMain():SV_Target0{return float4(1,0,0,1);}\n');
    writeFileSync(join(root, 'included.slang'),
      '#include "values.slang"\nfloat4 fragmentMain():SV_Target0{return float4(r,0,0,1);}\n');
    writeFileSync(join(root, 'values.slang'), '#include "red.slang"\n');
    for (const format of ['spv', 'dxil']) {
      const file = name => join(root, format, 'shaders', name + '.' + format);
      const time = name => statSync(file(name), {bigint: true}).mtimeNs;
      const build = () => run('--build', format, '-j', '2');
      writeFileSync(join(root, 'red.slang'), 'static const float r = .5;\n');
      run('-S', '.', '-B', format, '-G', 'Ninja', '-DENGINE_EXPERIMENTAL_VULKAN=' +
        (format === 'spv' ? 'ON' : 'OFF'));
      build();
      const constant = time('constant'), first = readFileSync(file('included'));
      writeFileSync(join(root, 'red.slang'), 'static const float r = .25;\n');
      build();
      assert.notDeepEqual(readFileSync(file('included')), first);
      const changed = time('included');
      build();
      assert.equal(time('included'), changed);
      assert.equal(time('constant'), constant);
    }
  } finally {
    rmSync(root, {recursive: true, force: true});
  }
});
