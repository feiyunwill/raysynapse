// SPDX-License-Identifier: MIT
// Read the declarations of the emitted modules. Slang can raise a profile
// while compiling code that is subsequently eliminated. This is a feature
// check for the current transport, not a replacement for spirv-val.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// SPIR-V 1.3, OpCapability. Keep the optional features in sync with
// vulkan/context.cpp and the checks before shader creation.
const baseline = new Set([0, 1, 50, 51]); // Matrix, Shader, ImageQuery, DerivativeControl
const sampleRateShading = 35;
const storageImageExtendedFormats = 49;
// The cloud renderer reads packed RG32UI rays. Its rebuild compute pass
// writes a new ray image as well as reading the previous one.
const cloudCompute = new Set(['open-sky-cloud-march.spv', 'open-sky-cloud-rebuild.spv']);
const cloudFragment = new Set(['open-sky-bolts-ps.spv', 'open-sky-over-plane.spv',
  'open-sky-over-near.spv', 'open-sky-over-near-many.spv']);
const path = process.argv[2];

function check(file) {
  const module = readFileSync(join(path, file));
  const word = i => module.readUInt32LE(i * 4);
  const length = module.length / 4;
  if (length < 5 || !Number.isInteger(length) || word(0) !== 0x07230203 ||
      word(1) < 0x10000 || word(1) > 0x10300 || !word(3) || word(4))
    throw new Error('Expected a SPIR-V module through 1.3 for Vulkan 1.1');
  const pressure = file === 'volume-diverge.spv' || file === 'volume-pressure.spv';
  const clouds = cloudCompute.has(file) || cloudFragment.has(file);
  let rayRead = false, rayWrite = false;
  let shader = false, perSample = false, extended = false, pressureImage = false, execution;
  for (let i = 5; i < length;) {
    const count = word(i) >>> 16, op = word(i) & 0xffff;
    if (!count || i + count > length) throw new Error(`Invalid instruction length at word ${i}`);
    if (op === 17) { // OpCapability
      if (count !== 2) throw new Error(`Invalid OpCapability at word ${i}`);
      const id = word(i + 1);
      if (id === sampleRateShading && (/-coverage-.*-ps\.spv$/.test(file) || file === 'volume-join4.spv'))
        perSample = true;
      else if (id === storageImageExtendedFormats && (pressure || clouds)) extended = true;
      else if (!baseline.has(id)) throw new Error(`Unsupported OpCapability ${id} at word ${i}`);
      if (id === 1) shader = true;
    }
    if (op === 10 || op === 15) { // OpExtension or OpEntryPoint
      const start = (i + (op === 10 ? 1 : 3)) * 4;
      const end = module.indexOf(0, start);
      if (end < start || end >= (i + count) * 4) throw new Error(`Invalid declaration at word ${i}`);
      const name = module.toString('utf8', start, end);
      if (op === 10) throw new Error(`Unsupported SPIR-V extension ${name}`);
      if (name !== 'main' || execution !== undefined)
        throw new Error(`Expected one main entry point, found ${name}`);
      execution = word(i + 1);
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
  if (pressure && (!extended || !pressureImage || execution !== 5))
    throw new Error('Expected a compute shader with StorageImageExtendedFormats for 3D RG32F pressure');
  if (clouds && (!extended || !rayRead || rayWrite !== (file === 'open-sky-cloud-rebuild.spv') ||
      execution !== (cloudCompute.has(file) ? 5 : 4)))
    throw new Error('Expected StorageImageExtendedFormats for the matching 2D RG32UI cloud ray stage');
  return {perSample, extended};
}

try {
  if (!path || process.argv.length !== 3)
    throw new Error('Use node tests/vulkan-shaders.mjs <staged-shader-directory>');
  const files = readdirSync(path).filter(name => name.endsWith('.spv'));
  if (!files.length) throw new Error(`No .spv files in ${path}`);
  let samples = 0, formats = 0;
  for (const file of files) {
    try {
      const {perSample, extended} = check(file);
      if (perSample) ++samples;
      if (extended) ++formats;
    } catch (error) {
      throw new Error(`${join(path, file)} ${error.message}`, { cause: error });
    }
  }
  console.log(`Checked ${files.length} SPIR-V modules in ${path}, ${samples} requiring sampleRateShading, ` +
    `${formats} requiring shaderStorageImageExtendedFormats.`);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
