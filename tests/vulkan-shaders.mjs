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
const path = process.argv[2];

function check(file) {
  const module = readFileSync(join(path, file));
  const word = i => module.readUInt32LE(i * 4);
  const length = module.length / 4;
  if (length < 5 || !Number.isInteger(length) || word(0) !== 0x07230203 ||
      word(1) < 0x10000 || word(1) > 0x10300 || !word(3) || word(4))
    throw new Error('Expected a SPIR-V module through 1.3 for Vulkan 1.1');
  let shader = false, perSample = false, entry = false;
  for (let i = 5; i < length;) {
    const count = word(i) >>> 16, op = word(i) & 0xffff;
    if (!count || i + count > length) throw new Error(`Invalid instruction length at word ${i}`);
    if (op === 17) { // OpCapability
      if (count !== 2) throw new Error(`Invalid OpCapability at word ${i}`);
      const id = word(i + 1);
      if (id === sampleRateShading && /-coverage-.*-ps\.spv$/.test(file)) perSample = true;
      else if (!baseline.has(id)) throw new Error(`Unsupported OpCapability ${id} at word ${i}`);
      if (id === 1) shader = true;
    }
    if (op === 10 || op === 15) { // OpExtension or OpEntryPoint
      const start = (i + (op === 10 ? 1 : 3)) * 4;
      const end = module.indexOf(0, start);
      if (end < start || end >= (i + count) * 4) throw new Error(`Invalid declaration at word ${i}`);
      const name = module.toString('utf8', start, end);
      if (op === 10) throw new Error(`Unsupported SPIR-V extension ${name}`);
      if (name !== 'main' || entry) throw new Error(`Expected one main entry point, found ${name}`);
      entry = true;
    }
    i += count;
  }
  if (!shader || !entry) throw new Error('Missing Shader capability or main entry point');
  return perSample;
}

try {
  if (!path || process.argv.length !== 3)
    throw new Error('Use node tests/vulkan-shaders.mjs <staged-shader-directory>');
  const files = readdirSync(path).filter(name => name.endsWith('.spv'));
  if (!files.length) throw new Error(`No .spv files in ${path}`);
  let optional = 0;
  for (const file of files) {
    try {
      if (check(file)) ++optional;
    } catch (error) {
      throw new Error(`${join(path, file)} ${error.message}`, { cause: error });
    }
  }
  console.log(`Checked ${files.length} SPIR-V modules in ${path}, ${optional} requiring sampleRateShading.`);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
