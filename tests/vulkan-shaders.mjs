// SPDX-License-Identifier: MIT
// Read the declarations of the emitted modules. Slang can raise a profile
// while compiling code that is subsequently eliminated. This is a feature
// check for the current transport, not a replacement for spirv-val.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// SPIR-V 1.3 except KHR query shaders (1.4). Keep the optional features in sync with
// vulkan/context.cpp and the checks before shader creation.
const baseline = new Set([0, 1, 50, 51]); // Matrix, Shader, ImageQuery, DerivativeControl
const sampleRateShading = 35;
const storageImageExtendedFormats = 49;
const rayQueryKHR = 4472;
const indexedCameras = new Set(['ray-ps.spv', 'physical-ray-ps.spv', 'physical-motion-ray-ps.spv',
  'atmosphere-ray-ps.spv', 'physical-coverage-ray-ps.spv', 'atmosphere-coverage-ray-ps.spv']);
// ShaderNonUniform, RuntimeDescriptorArray and SampledImageArrayNonUniformIndexing.
const indexedCaps = new Set([5301, 5302, 5307]);
// The cloud renderer reads packed RG32UI rays. Its rebuild compute pass
// writes a new ray image as well as reading the previous one.
const cloudCompute = new Set(['open-sky-cloud-march.spv', 'open-sky-cloud-rebuild.spv']);
const cloudFragment = new Set(['open-sky-bolts-ps.spv', 'open-sky-over-plane.spv',
  'open-sky-over-near.spv', 'open-sky-over-near-many.spv']);
// Narrow FSR stores need StorageImageExtendedFormats. Allow only the actual
// typed 2D writes of the six kernels (Rg16f=7, R16f=9, R8=15).
const fsrStores = new Map([
  ['fsr31-luma-instability-narrow.spv', [2, 9]],
  ['fsr31-luma-tile-narrow.spv', [7, 9]],
  ['fsr31-prepare-inputs-narrow.spv', [3, 7, 9]],
  ['fsr31-prepare-reactivity-narrow.spv', [4, 15]],
  ['fsr31-shading-change-narrow.spv', [15]],
  ['fsr31-shading-pyramid-narrow.spv', [7]],
]);
const path = process.argv[2];

function check(file) {
  const module = readFileSync(join(path, file));
  const word = i => module.readUInt32LE(i * 4);
  const length = module.length / 4;
  const camera = indexedCameras.has(file);
  const cutout = file === 'ray-first-cut.spv' || file === 'ray-edge-cut.spv';
  const indexed = camera || cutout;
  const query = indexed || file === 'ray-first.spv' || file === 'ray-edge.spv';
  const indexing = new Set();
  let descriptorExtension = false, instanceIndex = false, confirm = false;
  let queryCap = false, queryExtension = false, acceleration = false, trace = false;
  if (length < 5 || !Number.isInteger(length) || word(0) !== 0x07230203 ||
      word(1) < 0x10000 || word(1) > (query ? 0x10400 : 0x10300) || !word(3) || word(4))
    throw new Error(query ? 'Expected SPIR-V 1.4 for Vulkan ray queries' :
      'Expected a SPIR-V module through 1.3 for Vulkan 1.1');
  // A custom fragment can use the stock baked vertex shader. These
  // cameras reserve the leading vertex slot even when it is unused.
  const baked = file.includes('baked-') && /-(?:scene|center-pages|thin)-(?:vs|ps)\.spv$/.test(file);
  const fields = new Map(), locations = new Map();
  const pressure = file === 'volume-diverge.spv' || file === 'volume-pressure.spv';
  const clouds = cloudCompute.has(file) || cloudFragment.has(file);
  const stores = fsrStores.get(file);
  const observed = new Set();
  let rayRead = false, rayWrite = false;
  let shader = false, perSample = false, extended = false, pressureImage = false, execution;
  for (let i = 5; i < length;) {
    const count = word(i) >>> 16, op = word(i) & 0xffff;
    if (!count || i + count > length) throw new Error(`Invalid instruction length at word ${i}`);
    if (baked && op === 5 && count >= 3) { // OpName
      const start = (i + 2) * 4, end = module.indexOf(0, start);
      if (end < start || end >= (i + count) * 4) throw new Error(`Invalid OpName at word ${i}`);
      const field = /^(?:i|entryPointParam_vs\w+)\.(baked|lamps)$/.exec(module.toString('utf8', start, end));
      if (field) fields.set(word(i + 1), field[1]);
    }
    if (baked && op === 71 && count === 4 && word(i + 2) === 30) // OpDecorate Location
      locations.set(word(i + 1), word(i + 3));
    if (op === 17) { // OpCapability
      if (count !== 2) throw new Error(`Invalid OpCapability at word ${i}`);
      const id = word(i + 1);
      if (id === sampleRateShading && (/-coverage-.*-ps\.spv$/.test(file) || file === 'volume-join4.spv'))
        perSample = true;
      else if (id === storageImageExtendedFormats && (pressure || clouds || stores)) extended = true;
      else if (query && id === rayQueryKHR) queryCap = true;
      else if (indexed && indexedCaps.has(id)) indexing.add(id);
      else if (!baseline.has(id)) throw new Error(`Unsupported OpCapability ${id} at word ${i}`);
      if (id === 1) shader = true;
    }
    if (op === 10 || op === 15) { // OpExtension or OpEntryPoint
      const start = (i + (op === 10 ? 1 : 3)) * 4;
      const end = module.indexOf(0, start);
      if (end < start || end >= (i + count) * 4) throw new Error(`Invalid declaration at word ${i}`);
      const name = module.toString('utf8', start, end);
      if (op === 10) {
        if (query && name === 'SPV_KHR_ray_query') queryExtension = true;
        else if (indexed && name === 'SPV_EXT_descriptor_indexing') descriptorExtension = true;
        else if (!query || name !== 'SPV_KHR_storage_buffer_storage_class')
          throw new Error(`Unsupported SPIR-V extension ${name}`);
        i += count;
        continue;
      }
      if (name !== 'main' || execution !== undefined)
        throw new Error(`Expected one main entry point, found ${name}`);
      execution = word(i + 1);
    }
    if (op === 5341) acceleration = true; // OpTypeAccelerationStructureKHR
    if (op === 4473) trace = true; // OpRayQueryInitializeKHR
    if (op === 4476) confirm = true; // OpRayQueryConfirmIntersectionKHR
    if (op === 6020) instanceIndex = true; // OpRayQueryGetIntersectionInstanceIdKHR
    if (op === 25 && stores) {
      if (count < 9) throw new Error(`Invalid OpTypeImage at word ${i}`);
      if (word(i + 7) === 2) {
        const format = word(i + 8);
        if (word(i + 3) !== 1 || word(i + 5) || word(i + 6) || !stores.includes(format))
          throw new Error(`Unexpected FSR storage image format ${format} at word ${i}`);
        observed.add(format);
      }
    }
    if (op === 25 && pressure) { // OpTypeImage
      if (count < 9) throw new Error(`Invalid OpTypeImage at word ${i}`);
      if (word(i + 7) === 2) { // Storage image. The pressure solver writes one 3D RG32F image.
        if (word(i + 3) !== 2 || word(i + 8) !== 6)
          throw new Error(`Expected a 3D RG32F pressure image at word ${i}`);
        pressureImage = true;
      }
    }
    if (op === 25 && clouds) {
      if (count < 9) throw new Error(`Invalid OpTypeImage at word ${i}`);
      const format = word(i + 8), usage = word(i + 7);
      if (format === 35) { // Rg32ui
        if (word(i + 3) !== 1 || word(i + 5) || word(i + 6) || (usage !== 1 && usage !== 2))
          throw new Error(`Expected a single-sample 2D cloud ray image at word ${i}`);
        if (usage === 1) rayRead = true;
        else rayWrite = true;
      } else if (format && !(file === 'open-sky-cloud-march.spv' && format === 2 && usage === 2) &&
                 !(file === 'open-sky-cloud-rebuild.spv' && format === 30 && usage === 1))
        throw new Error(`Unexpected cloud image format ${format} at word ${i}`);
    }
    i += count;
  }
  if (!shader || execution === undefined) throw new Error('Missing Shader capability or main entry point');
  if (perSample && execution !== 4) throw new Error('Expected per-sample shading in a fragment shader');
  if (stores && (!extended || execution !== 5 || observed.size !== stores.length))
    throw new Error('Expected the narrow FSR compute storage image formats and capability');
  if (pressure && (!extended || !pressureImage || execution !== 5))
    throw new Error('Expected a compute shader with StorageImageExtendedFormats for 3D RG32F pressure');
  if (clouds && (!extended || !rayRead || rayWrite !== (file === 'open-sky-cloud-rebuild.spv') ||
      execution !== (cloudCompute.has(file) ? 5 : 4)))
    throw new Error('Expected StorageImageExtendedFormats for the matching 2D RG32UI cloud ray stage');
  if (query ? (!queryCap || !queryExtension || !acceleration || !trace || execution !== (camera ? 4 : 5) ||
               word(1) !== 0x10400) : (acceleration || trace))
    throw new Error('Expected KHR ray queries only in the SPIR-V 1.4 shadow passes and tracing cameras');
  if (indexed && (!descriptorExtension || indexing.size !== indexedCaps.size ||
      perSample !== file.includes('-coverage-')))
    throw new Error('Expected indexed sampled textures and coverage matching the ray query program');
  if (cutout && (!confirm || !instanceIndex))
    throw new Error('Expected candidate alpha testing by acceleration-structure instance index');
  for (const [id, field] of fields) {
    const expected = field === 'baked' ? 10 : 11;
    if (locations.get(id) !== expected)
      throw new Error(`Baked varying ${field} uses location ${locations.get(id)}, expected ${expected}`);
  }
  if ((file === 'baked-scene-vs.spv' || file === 'rays-baked-material-ray_surface-occlusion-center-pages-ps.spv') &&
      fields.size !== 2)
    throw new Error('Expected the named baked and lamps varyings in the linked camera controls');
  return {perSample, extended, query, indexed};
}

try {
  if (!path || process.argv.length !== 3)
    throw new Error('Use node tests/vulkan-shaders.mjs <staged-shader-directory>');
  const files = readdirSync(path).filter(name => name.endsWith('.spv'));
  if (!files.length) throw new Error(`No .spv files in ${path}`);
  let samples = 0, formats = 0, queries = 0, indexedPrograms = 0;
  for (const file of files) {
    try {
      const {perSample, extended, query, indexed} = check(file);
      if (indexed) ++indexedPrograms;
      if (query) ++queries;
      if (perSample) ++samples;
      if (extended) ++formats;
    } catch (error) {
      throw new Error(`${join(path, file)} ${error.message}`, { cause: error });
    }
  }
  console.log(`Checked ${files.length} SPIR-V modules in ${path}, ${samples} requiring sampleRateShading, ` +
    `${formats} requiring shaderStorageImageExtendedFormats, ${queries} requiring VK_KHR_ray_query, ` +
    `${indexedPrograms} requiring sampled texture descriptor indexing.`);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
