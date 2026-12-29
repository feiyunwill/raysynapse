// SPDX-License-Identifier: MIT
// Compare one feature during development or all prepared executables together.
// Building and reserving the GPU stay separate from running this command.
import {spawnSync} from 'node:child_process';
import {existsSync, mkdirSync, realpathSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {parseArgs} from 'node:util';

const profiles = ['compare', 'pipeline', 'state', 'pages', 'sky', 'open-sky', 'output', 'deformation', 'occlusion',
  'streaming', 'temporal', 'debug', 'outline', 'baked', 'diffuse', 'reflections', 'hidden', 'planar',
  'light-points', 'fog', 'volumes', 'thin', 'material', 'terrain', 'lobes', 'scatter', 'behind',
  'field', 'graph', 'weather', 'indirect', 'clusters'];
// Hardware checks are explicit. With --software they require the unsupported fallback.
const rayProfiles = ['ray-shadows', 'ray-transport'];
const selectable = [...profiles, ...rayProfiles];
const usage = `node tests/vulkan-run.mjs <vulkan-device-dir> <new-output-dir> [--d3d12 <device-dir>]
  [--only <profile>] [--window] [--timing] [--software] [--json]
Profiles include ${profiles.join(', ')}.
Use --only for the separate ray profiles ${rayProfiles.join(', ')}.
Supply directories containing engine-vulkan-* and shaders/. Build the selected targets first.
The window check needs Windows. The D3D12 reference is optional. No builds or downloads.
Use --software for an offscreen Vulkan CPU diagnostic. Use --timing to check Vulkan profiler counters.`;
const tool = file => join(import.meta.dirname, file);
const exe = (dir, name) => join(dir, 'engine-vulkan-' + name + (process.platform === 'win32' ? '.exe' : ''));

function run(output, id, command, args) {
  const result = spawnSync(command, args, {encoding: 'utf8', windowsHide: true});
  const log = join(output, id + '.log');
  writeFileSync(log, (result.stdout || '') + (result.stderr || ''));
  if (result.error || result.status !== 0)
    throw new Error(`${id} failed (${result.error?.message ?? result.signal ?? result.status}). See ${log}`);
  return result.stdout.trim();
}

function main() {
  const {values, positionals} = parseArgs({allowPositionals: true, options: {
    d3d12: {type: 'string'}, only: {type: 'string'}, window: {type: 'boolean'},
    software: {type: 'boolean'}, timing: {type: 'boolean'},
    json: {type: 'boolean'}, help: {type: 'boolean', short: 'h'},
  }});
  if (values.help) return console.log(usage);
  if (positionals.length !== 2 || (values.only !== undefined && !selectable.includes(values.only)))
    throw new Error(usage);
  const [device, output] = positionals.map(p => resolve(p));
  const names = values.only ? [values.only] : profiles;
  if (values.software && values.d3d12 !== undefined && rayProfiles.includes(values.only))
    throw new Error('Run ray fallback checks with --software alone. Hardware captures require different controls.');
  const builds = [['vulkan', device]];
  if (values.d3d12 !== undefined) {
    if (process.platform !== 'win32' || !values.d3d12)
      throw new Error('D3D12 requires a Windows build directory.');
    builds.push(['d3d12', resolve(values.d3d12)]);
  }
  const canonical = path => realpathSync.native(path).toLowerCase();
  if (builds.length === 2 && canonical(device) === canonical(builds[1][1]))
    throw new Error('Use separate build trees for the Vulkan and D3D12 executables.');
  if (values.software && values.window)
    throw new Error('Use --software for offscreen Vulkan checks without --window.');
  const adapter = values.software ? ['--software'] : [];
  if (values.timing && !existsSync(exe(device, 'timing')))
    throw new Error('Build the missing engine-vulkan-timing target for Vulkan.');
  if (values.window && process.platform !== 'win32')
    throw new Error('The HWND and host callback check requires Windows.');
  for (const [api, dir] of builds) {
    // All tests use the stock vertex modules. Reject a stale mixed shader
    // folder so a second Vulkan executable cannot masquerade as D3D12.
    const expected = api === 'vulkan' ? 'spv' : 'dxil';
    const other = api === 'vulkan' ? 'dxil' : 'spv';
    for (const profile of new Set(names.map(n => n === 'compare' ? 'forward' : 'scene'))) {
      const stem = join(dir, 'shaders', profile + '-vs.');
      if (!existsSync(stem + expected) || existsSync(stem + other))
        throw new Error(`Use a clean ${api} build with ${stem + expected} and no ${stem + other}.`);
    }
    for (const name of api === 'vulkan' && values.window ? [...names, 'window'] : names) {
      if (!existsSync(exe(dir, name)))
        throw new Error(`Build the missing engine-vulkan-${name} target for ${api} in ${dir}.`);
    }
  }
  if (existsSync(output)) throw new Error(`Choose a fresh capture folder. Keeping ${output}.`);
  mkdirSync(dirname(output), {recursive: true});
  mkdirSync(output);
  const checks = [];
  function record(name, result) {
    checks.push({name, result});
    if (!values.json) console.log(name, result);
  }
  record('shaders', run(output, 'shaders', process.execPath,
    [tool('vulkan-shaders.mjs'), join(device, 'shaders')]));
  for (const name of names) {
    const captures = [];
    for (const [api, dir] of builds) {
      const folder = join(output, api, name);
      run(output, api + '-' + name, exe(dir, name),
        [join(dir, 'shaders'), folder, ...(api === 'vulkan' ? adapter : [])]);
      captures.push(folder);
    }
    const result = run(output, 'check-' + name, process.execPath, [tool('vulkan-images.mjs'), ...captures]);
    record(name, result.split('\n').at(-1));
  }
  if (values.timing) record('timing', run(output, 'vulkan-timing', exe(device, 'timing'),
    [join(device, 'shaders'), join(output, 'vulkan', 'timing'), ...adapter]));
  if (values.window) record('window', run(output, 'vulkan-window', exe(device, 'window'),
    [join(device, 'shaders'), join(output, 'vulkan', 'window')]));
  const summary = JSON.stringify({output, software: Boolean(values.software), builds: Object.fromEntries(builds), checks}, null, 2);
  writeFileSync(join(output, 'results.json'), summary + '\n');
  if (values.json) console.log(summary);
}
try {
  main();
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
