// SPDX-License-Identifier: MIT
// A finished Windows game may copy a runtime from the folder its owner names.
// On first use its complete signed set is locked. Later runs compare that lock.
// Nothing is downloaded or copied from incidental build folders.
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, copyFileSync, fsyncSync, linkSync, lstatSync, mkdirSync, mkdtempSync, openSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, parse, resolve } from 'node:path';
import { coded } from './errors.mjs';

const SETS = {
  nvidia: {
    signer: 'NVIDIA Corporation',
    files: ['sl.interposer.dll', 'sl.common.dll', 'sl.dlss.dll', 'nvngx_dlss.dll'],
    licences: ['Streamline-LICENSE.txt', 'DLSS-LICENSE.txt'],
  },
  amd: {
    signer: 'Advanced Micro Devices',
    files: ['amd_fidelityfx_loader_dx12.dll', 'amd_fidelityfx_upscaler_dx12.dll'],
    licences: ['AMD-LICENSE.txt'],
  },
};
const manifestName = 'upscale-runtime.json';
const fail = (file, message) => { throw coded(Error(`${file}: ${message}. Check the named file and rerun ./dev package. The last package was kept.`), 'RS-PACKAGE-DLL', { stage: 'package', file }); };
const digest = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
const validVersion = (value) => typeof value === 'string' && /^\d+\.\d+\.\d+\.\d+$/.test(value) &&
  value.split('.').every((part) => Number(part) <= 65535 && String(Number(part)) === part);
const changed = (file, message, lock) => fail(file, `${message}. Restore the locked file, or after checking a trusted update remove ${lock} and rerun ./dev package`);

// Also excludes leftovers in an arbitrary nested build directory. Windows DLLs
// never enter a browser package; native vendor files enter only through the lock.
export const isUpscaleRuntimePath = (path) => path.split(/[\\/]/).some((part) =>
  /^(?:vendor|nvidia|amd|streamline|dlss|fidelityfx)$/i.test(part) ||
  /^(?:sl\..*|nvngx.*|amd_fidelityfx.*)\.dll$/i.test(part) || part.toLowerCase() === manifestName);

function regular(file, directory = false) {
  let at = resolve(file);
  for (;;) {
    const info = lstatSync(at, { throwIfNoEntry: false });
    if (!info || info.isSymbolicLink() || (at === resolve(file) ? !(directory ? info.isDirectory() : info.isFile()) : !info.isDirectory()))
      fail(file, 'use an existing local file or folder without links');
    const parent = dirname(at);
    if (parent === at) break;
    at = parent;
  }
}

function object(value, keys, file) {
  if (!value || Array.isArray(value) || typeof value !== 'object' || Object.keys(value).some((key) => !keys.includes(key)))
    fail(file, `expected only ${keys.join(', ')}`);
}

function namedFile(folder, name) {
  const file = join(folder, name);
  regular(folder, true);
  // Windows usually resolves case-insensitively; inspect the actual name too.
  if (!readdirSync(folder).includes(name)) fail(file, 'use this exact filename');
  regular(file);
  return file;
}

function entries(values, names, binary, file) {
  if (!Array.isArray(values) || values.length !== names.length) fail(file, `list exactly ${names.join(', ')}`);
  const found = new Set();
  for (const value of values) {
    object(value, binary ? ['name', 'version', 'sha256'] : ['name', 'sha256'], file);
    if (!names.includes(value.name) || found.has(value.name)) fail(file, `list each exact name once: ${names.join(', ')}`);
    found.add(value.name);
    if (!/^[a-f0-9]{64}$/.test(value.sha256)) fail(file, `${value.name} needs a lowercase SHA-256 pin`);
    if (binary && !validVersion(value.version))
      fail(file, `${value.name} needs its exact four-part Windows file version`);
  }
  return values.map((value) => ({ ...value }));
}

// The injectable inspector is used by tests with invented bytes. The CLI has no
// trust override. Production uses Windows' cache-only Authenticode verification.
export function inspectWindowsSignature(file) {
  if (process.platform !== 'win32') fail(file, 'signature verification requires Windows');
  const shell = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32/WindowsPowerShell/v1.0/powershell.exe');
  const command = Buffer.from(readFileSync(join(import.meta.dirname, 'upscale-signature.ps1'), 'utf8'), 'utf16le').toString('base64');
  const result = spawnSync(shell, ['-NoLogo', '-NoProfile', '-NonInteractive', '-EncodedCommand', command], {
    encoding: 'utf8', windowsHide: true, timeout: 30000, maxBuffer: 1024 * 1024,
    env: { ...process.env, RAYSYNAPSE_UPSCALE_VERIFY_FILE: file },
  });
  if (result.error || result.status !== 0) fail(file, `Windows could not verify the signature (${result.error?.message ?? result.stderr.trim() ?? 'no result'})`);
  try { return JSON.parse(result.stdout.replace(/^\uFEFF/, '').trim()); }
  catch { fail(file, 'Windows returned no signature result'); }
}

function signature(file, provider, inspect) {
  let actual;
  try { actual = inspect(file); }
  catch (error) { fail(file, `signature verification failed (${error.message})`); }
  if (actual?.trusted !== true || actual.signer !== SETS[provider].signer)
    fail(file, `a trusted signature from ${SETS[provider].signer} is required`);
  if (!validVersion(actual.version)) fail(file, 'a valid four-part Windows file version is required');
  return actual;
}

function verify(folder, provider, set, inspect, lock) {
  for (const entry of [...set.files, ...set.licences]) {
    const file = namedFile(folder, entry.name);
    if (digest(file) !== entry.sha256) changed(file, 'SHA-256 differs from the runtime lock', lock);
    if (entry.version) {
      const actual = signature(file, provider, inspect);
      if (actual.version !== entry.version) changed(file, `file version ${actual.version} differs from the locked ${entry.version}`, lock);
      if (digest(file) !== entry.sha256) fail(file, 'file changed during signature verification');
    }
  }
}

function createLock(root, inspect, report) {
  const file = join(root, manifestName), manifest = { schema: 1 };
  for (const [provider, definition] of Object.entries(SETS)) {
    const folder = join(root, provider);
    if (!lstatSync(folder, { throwIfNoEntry: false })) continue;
    regular(folder, true);
    const files = definition.files.map((name) => {
      const path = namedFile(folder, name);
      const sha256 = digest(path), actual = signature(path, provider, inspect);
      if (digest(path) !== sha256) fail(path, 'file changed during signature verification');
      return { name, version: actual.version, sha256 };
    });
    const licences = definition.licences.map((name) => {
      const path = namedFile(folder, name);
      if (!readFileSync(path).length) fail(path, 'the complete notice text is required');
      return { name, sha256: digest(path) };
    });
    manifest[provider] = { files, licences };
  }
  if (Object.keys(manifest).length === 1) fail(file, 'no complete runtime set found in nvidia/ or amd/');

  // Publish a complete file without replacing a lock another invocation may
  // have just written. A same-volume hard link is atomic and refuses an existing
  // destination. The source folder must be local and writable by the game owner.
  const work = mkdtempSync(join(root, '.upscale-runtime-'));
  try {
    const pending = join(work, manifestName);
    const handle = openSync(pending, 'wx', 0o600);
    try { writeFileSync(handle, JSON.stringify(manifest, null, 2) + '\n'); fsyncSync(handle); }
    finally { closeSync(handle); }
    try { linkSync(pending, file); }
    catch (error) {
      if (error.code === 'EEXIST') return; // Read and compare the existing lock below.
      fail(file, `could not write the runtime lock (${error.message})`);
    }
  } finally { rmSync(work, { recursive: true, force: true }); }
  report(`Created upscaling runtime lock: ${file}`);
}

// Call only inside the Windows package transaction, with its fresh output folder.
// The input folder contains nvidia/ and/or amd/. The lock is created after checking
// the complete set if it is absent; an existing lock is never rewritten. Each
// provider's output lock is self-contained and contains no source-machine paths.
export function stageUpscaleRuntime(source, destination, { inspect = inspectWindowsSignature, report = (line) => process.stderr.write(line + '\n') } = {}) {
  if (!source) return [];
  const root = resolve(source);
  if (/^(?:\\\\|\/\/)/.test(source) || (process.platform === 'win32' && !/^[a-z]:\\$/i.test(parse(root).root)))
    fail(source, 'use a folder on a local fixed drive');
  regular(root, true);
  const file = join(root, manifestName);
  if (!lstatSync(file, { throwIfNoEntry: false })) createLock(root, inspect, report);
  regular(file);
  let manifest;
  try { manifest = JSON.parse(readFileSync(file, 'utf8')); }
  catch { fail(file, 'expected a JSON runtime lock'); }
  object(manifest, ['schema', 'nvidia', 'amd'], file);
  if (manifest.schema !== 1 || !Object.keys(SETS).some((key) => Object.hasOwn(manifest, key)))
    fail(file, 'schema must be 1 and at least one complete provider is required');
  const notices = [];
  for (const provider of Object.keys(SETS)) {
    if (!Object.hasOwn(manifest, provider)) continue;
    object(manifest[provider], ['files', 'licences'], file);
    const set = {
      files: entries(manifest[provider].files, SETS[provider].files, true, file),
      licences: entries(manifest[provider].licences, SETS[provider].licences, false, file),
    };
    const input = join(root, provider), output = join(destination, 'vendor', provider);
    verify(input, provider, set, inspect, file);
    mkdirSync(output, { recursive: true });
    for (const entry of [...set.files, ...set.licences]) copyFileSync(join(input, entry.name), join(output, entry.name));
    verify(output, provider, set, inspect, file);
    writeFileSync(join(output, manifestName), JSON.stringify({ schema: 1, provider, signer: SETS[provider].signer, ...set }, null, 2) + '\n');
    notices.push(...set.licences.map((entry) => `../vendor/${provider}/${entry.name}`));
  }
  return notices;
}
