// SPDX-License-Identifier: MIT
// A source-only check. Compiled dependencies, installed files, shader reflection
// and actual device traces are separate checks. No Git or build tree required.
import { readFileSync, readdirSync } from 'node:fs';
import { posix, resolve } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const root = resolve(import.meta.dirname, '..');
const read = file => readFileSync(resolve(root, file), 'utf8');
export const exceptions = JSON.parse(read('tools/architecture-exceptions.json'));

export function sources() {
  const files = new Map();
  for (const raw of readdirSync(resolve(root, 'engine'), { recursive: true })) {
    const file = 'engine/' + raw.replaceAll('\\', '/');
    if (/\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|inl|inc|def|ixx|cppm|[mc]?js|cmake)$|\/CMakeLists\.txt$/.test(file))
      files.set(file, read(file));
  }
  return files;
}

const backends = ['d3d12', 'vulkan', 'webgpu'];
const layers = ['rhi', 'graph', 'passes'];
const owners = new Map([
  ['engine/device/passes/focus.hpp', 'Focus blur'],
  ['engine/device/passes/focus-graph.hpp', 'Focus blur'],
  ['engine/device/passes/focus.cpp', 'Focus blur'],
  ['engine/device/passes/frame-imports.hpp', 'Frame submission'],
  ['engine/device/passes/field.hpp', 'Persistent fields'],
  ['engine/device/passes/field-order.hpp', 'Persistent fields'],
  ['engine/device/passes/field.cpp', 'Persistent fields'],
  ['engine/device/passes/forward.hpp', 'Forward views'],
  ['engine/device/passes/forward-draw.hpp', 'Forward views'],
  ['engine/device/passes/cull.hpp', 'Forward views'],
  ['engine/device/passes/mixed.hpp', 'Camera depth and composition'],
  ['engine/device/passes/stream.hpp', 'Geometry streaming'],
  ['engine/device/passes/stream.cpp', 'Geometry streaming'],
  ['engine/device/passes/deform.hpp', 'Geometry streaming'],
  ['engine/device/passes/visibility.hpp', 'Visibility and occlusion'],
  ['engine/device/passes/cluster-walk.hpp', 'Cluster selection'],
  ['engine/device/passes/sky.hpp', 'Sky and atmosphere'],
  ['engine/device/passes/volume.hpp', 'Volume simulation'],
  ['engine/device/passes/pages.hpp', 'Shadow pages'],
  ['engine/device/passes/lighting.hpp', 'Diffuse lighting'],
  ['engine/device/passes/occlusion.hpp', 'Ambient occlusion'],
  ['engine/device/passes/rays.hpp', 'Ray tracing'],
  ['engine/device/passes/material.hpp', 'Camera materials'],
  ['engine/device/passes/transparency.hpp', 'Transparency'],
  ['engine/device/passes/reconstruction.hpp', 'Reconstruction'],
  ['engine/device/passes/temporal.hpp', 'Temporal history'],
  ['engine/device/passes/output.hpp', 'Output'],
  ['engine/device/passes/bloom.hpp', 'Bloom'],
  ['engine/device/passes/upscale-bridge.hpp', 'Upscaling inputs'],
  ['engine/device/passes/fog.hpp', 'Fog'],
  ['engine/device/passes/weather.hpp', 'Weather'],
]);
const device = 'engine/device/';
const tests = /(?:^|\/)tests\/|(?:^|[./_-])tests?\.\w+$/;
function layer(path) {
  if (/^engine\/(render|world)\//.test(path)) return 'core';
  if (path.startsWith('engine/materials/') || path === 'engine/assets/tool-revision.hpp') return 'materials';
  if (!path.startsWith(device)) return 'other';
  const [dir, child] = path.slice(device.length).split('/');
  if (!child || dir === 'upscaling') return 'policy';
  if (backends.includes(dir) || layers.includes(dir)) return dir;
  return 'unknown';
}

const allowed = {
  core: ['core'],
  rhi: ['rhi'],
  graph: ['graph', 'rhi'],
  passes: ['passes', 'graph', 'rhi', 'core', 'policy'],
  policy: ['core', 'policy', 'materials', 'passes', 'graph', 'rhi'],
};
// Existing callback fields permit native declarations only in LastPass::Frame.
// A matching type in another struct, or a call in the same file, is an escape.
function withoutBorrowedHandles(code) {
  return code.replace(/^\s*struct\s+(?:ID3D12(?:Device|CommandQueue|GraphicsCommandList)|WGPU(?:Device|Queue|RenderPassEncoder)Impl);/gm, '')
    .replace(/struct\s+Frame\s*\{[^]*?\};/, frame => frame
      .replace(/\bVk(?:Instance|PhysicalDevice|Device|Queue|CommandBuffer|RenderPass)\s+\w+\s*=\s*VK_NULL_HANDLE;/g, '')
      .replace(/\b(?:ID3D12(?:Device|CommandQueue|GraphicsCommandList)|WGPU(?:Device|Queue|RenderPassEncoder)Impl)\*\s+\w+\s*=\s*nullptr;/g, ''));
}

const native = /\b(?:vk[A-Z]\w*|Vk[A-Z]\w*|VK_\w+|D3D12\w*|ID3D12\w+|(?:I?DXGI|WGPU)\w+|wgpu::|wgpu[A-Z]\w*|emscripten_\w+|EM_(?:ASM|JS))\b|(?:\.|->)\s*(?:Dispatch(?:Workgroups)?|Draw(?:Indexed)?Instanced|SetPipelineState|SetBindGroup|setBindGroup|dispatchWorkgroups|beginRenderPass|beginComputePass)\s*\(/;
const sdk = /^(?:vulkan\/|webgpu\/|emscripten\/|d3d12|dxgi|windows\.h)/i;
const stripComments = text => text.replace(/"(?:\\.|[^"\\\n])*"|\/\/[^\n]*|\/\*[^]*?\*\//g,
  token => token.startsWith('/') ? ' ' : token);

// Resolve relative includes through the whole source tree. An intermediate
// helper outside the protected layer cannot smuggle an API dependency into it.
function include(file, path, files) {
  const name = path.replaceAll('\\', '/');
  const local = posix.join(posix.dirname(file), name);
  if (files.has(local)) return local;
  if (name.startsWith('engine/')) return posix.normalize(name);
  if (name.startsWith('.')) return local;
  return undefined;
}

function sourceEdges(files, report, observe, passOwners) {
  const edges = new Map();
  for (const [file, text] of files) {
    if (tests.test(file) || /(?:\.cmake|CMakeLists\.txt)$/.test(file)) continue;
    const here = layer(file);
    if (here === 'unknown') report('ARC-02', file, 'classify this device source in an owning layer');
    if (here === 'passes' && !passOwners.get(file)?.trim())
      report('ARC-02', file, 'register the shared pass owner');
    const code = stripComments(text);
    const refs = [];
    edges.set(file, refs);
    for (const [, path] of code.matchAll(/^\s*#\s*include\s*[<"]([^>"]+)[>"]/gm)) {
      const target = include(file, path, files);
      if (target) refs.push(target);
      else if (sdk.test(path) && allowed[here] &&
          !(file === device + 'last-pass.hpp' && path === 'vulkan/vulkan_core.h') &&
          !(file === device + 'transport.cpp' && path === 'emscripten/emscripten.h'))
        report('ARC-05', file, 'move the native include ' + path + ' to its adapter');
    }
    const api = backends.includes(here);
    if (api) {
      if (/\bPipeline::submit\s*\(/.test(code)) observe('ARC-02', file, 'Pipeline::submit', 'frame submission');
      if (/\brun\s*\(\s*(?:focus\.)?(?:GATHER|gather)\s*,/.test(code)) {
        const method = code.match(/\bvoid\s+((?:Focus::Camera::)?(?:encode|record))\s*\(/)?.[1];
        const symbol = /\bclass\s+FocusPass\b/.test(code) ? 'FocusPass::' + method : method;
        observe('ARC-02', file, symbol, 'layered blur');
      }
      for (const to of refs) if (backends.includes(layer(to)) && layer(to) !== here)
        report('ARC-05', file, 'keep adapters independent of ' + to);
    }
    if (!allowed[here]) continue;
    let body = code;
    if (file === device + 'last-pass.hpp' && /class\s+LastPass\b/.test(body) && /struct\s+Frame\b/.test(body)) {
      observe('ARC-05', file, 'LastPass::Frame', 'borrowed callback handles');
      body = withoutBorrowedHandles(body);
    }
    if (file === device + 'transport.cpp' && /\bPipeline::prepareShadows\s*\(/.test(body) &&
        body.includes('emscripten_log(EM_LOG_CONSOLE | EM_LOG_WARN, "%s", reason);')) {
      observe('ARC-05', file, 'Pipeline::prepareShadows', 'browser fallback warning');
      body = body.replace('emscripten_log(EM_LOG_CONSOLE | EM_LOG_WARN, "%s", reason);', '');
    }
    const hit = native.exec(body.replace(/"(?:\\.|[^"\\\n])*"/g, ''));
    if (hit) report('ARC-05', file, 'move ' + hit[0] + ' behind a native adapter');
  }
  for (const [start, refs] of edges) {
    const from = layer(start);
    if (!allowed[from]) continue;
    const seen = new Set([start]);
    function visit(next) {
      for (const to of next) {
        if (seen.has(to)) continue;
        seen.add(to);
        const dest = layer(to);
        if (!allowed[from].includes(dest) || tests.test(to) ||
            (from === 'policy' && /\.(?:hpp|inl|def)$/.test(start) && layers.includes(dest))) {
          report('ARC-01', start, 'remove the dependency on ' + to);
          continue;
        }
        visit(edges.get(to) ?? []);
      }
    }
    visit(refs);
  }
}

// Check literal library edges. Generator expressions, compiler depfiles and
// actual exports need the configured builds for each target.
function buildEdges(files, report) {
  const limits = {
    'engine-render': ['glm::glm'], 'engine-rhi': [], 'engine-graph': ['engine-rhi'],
    'engine-passes': ['engine-render', 'engine-graph', 'engine-rhi'],
  };
  for (const [file, text] of files) {
    if (!/(?:\.cmake|CMakeLists\.txt)$/.test(file)) continue;
    const code = text.replace(/#[^\n]*/g, '');
    for (const [, name, args] of code.matchAll(/\btarget_link_libraries\s*\(\s*([\w:-]+)\s+([^)]*)\)/gi)) {
      if (!Object.hasOwn(limits, name)) continue;
      for (const target of args.match(/\b[\w:-]+/g) ?? []) {
        if (/^(PUBLIC|PRIVATE|INTERFACE)$/.test(target)) continue;
        if (!limits[name].includes(target.replace(/^engine::/, 'engine-')))
          report('ARC-01', file, 'remove undeclared link ' + name + ' -> ' + target);
      }
    }
    for (const [, args] of code.matchAll(/\binstall\s*\(((?:[^")]|"[^"]*")*)\)/gi)) {
      if (/(?:^|\/|\s)(?:rhi|graph|passes)\//.test(args))
        report('ARC-01', file, 'remove private implementation headers from install()');
      if (/\bDIRECTORY\s+\$\{_rs_dirs\}/.test(args)) {
        const excluded = [...args.matchAll(/\bREGEX\s+"([^"]+)"\s+EXCLUDE/g)].map(([, re]) => new RegExp(re));
        for (const dir of layers) if (!excluded.some(re => re.test('device/' + dir + '/private.hpp') || re.test('device/' + dir)))
          report('ARC-01', file, 'exclude device/' + dir + ' from installed headers');
      }
    }
  }
}

const key = ({ rule, file, symbol, operation }) => [rule, file, symbol, operation].join(' ');
export function violations(files, entries = exceptions, passOwners = owners) {
  const problems = [];
  const report = (rule, file, issue) => problems.push(rule + ' ' + file + ': ' + issue);
  const pending = new Set(entries.map(key));
  if (entries.length !== pending.size) report('ARC-08', 'exceptions', 'remove duplicated entries');
  for (const entry of entries) {
    if (!entry.owner?.trim() || !entry.reason?.trim() || !entry.safety?.trim() || !entry.trigger?.trim() ||
        !files.has(entry.test) || !tests.test(entry.test) || !files.has(entry.file))
      report('ARC-08', key(entry), 'supply a real owner, source, reason, safety contract, test and review trigger');
    if (entry.expires !== undefined && !(Date.parse(entry.expires) > Date.now()))
      report('ARC-08', key(entry), 'expired exception, remove the old operation');
  }
  function observe(rule, file, symbol, operation) {
    if (!pending.delete(key({rule, file, symbol, operation})))
      report(rule, file, 'unregistered ' + symbol + ' (' + operation + '), move it to its owning layer');
  }
  sourceEdges(files, report, observe, passOwners);
  buildEdges(files, report);
  for (const name of pending) report('ARC-08', name, 'remove the stale exception');
  return problems;
}

export function additions(base, current) {
  return current.filter(entry => !base.some(before => isDeepStrictEqual(entry, before))).map(key);
}

if (import.meta.main) {
  const [flag, file, ...extra] = process.argv.slice(2);
  if (flag !== '--base' || !file || extra.length) {
    console.error('Usage: node tools/architecture.mjs --base <previous-architecture-exceptions.json>');
    process.exitCode = 2;
  } else {
    const added = additions(JSON.parse(readFileSync(file, 'utf8')), exceptions);
    if (added.length) {
      console.error('ARC-08: new or expanded exemptions require independent review:\n' + added.join('\n'));
      process.exitCode = 1;
    }
  }
}
