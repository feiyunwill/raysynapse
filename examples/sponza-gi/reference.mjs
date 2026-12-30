// SPDX-License-Identifier: MIT
// Score unmodified, stationary SDR captures. Never register or resample a candidate.
import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { PNG } from 'pngjs';

const usage = 'node examples/sponza-gi/reference.mjs CAPTURE_DIR PEER.png HALF.png FINAL.png REPEAT.png [--json]';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

export function readFrame(file, { width, height }) {
  const bytes = readFileSync(file);
  if (bytes.length < 33 || bytes.readUInt32BE(16) !== width || bytes.readUInt32BE(20) !== height ||
      bytes[24] !== 8 || ![2, 6].includes(bytes[25])) {
    throw new Error(file + ' must be a ' + width + ' × ' + height + ' RGB8 or RGBA8 PNG');
  }
  const { data } = PNG.sync.read(bytes);
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] !== 255) throw new Error(file + ' contains transparency');
  }
  return { data, hash: sha(bytes) };
}

// Clipped central differences reduce the influence of very bright edges. Look for an
// integer camera shift, keeping exactly the same interior samples at every offset.
function edges({ data }, width) {
  const y = new Float32Array(data.length / 4);
  const out = new Float32Array(y.length);
  for (let i = 0; i < y.length; i++) {
    y[i] = .2126 * data[i * 4] + .7152 * data[i * 4 + 1] + .0722 * data[i * 4 + 2];
  }
  for (let i = width; i < y.length - width; i++) {
    out[i] = Math.min(32, Math.abs(y[i + 1] - y[i - 1]) + Math.abs(y[i + width] - y[i - width]));
  }
  return out;
}

function alignment(reference, image, { width, height }) {
  let best = { correlation: -1 };
  const b = edges(image, width);
  const step = Math.max(1, Math.floor(Math.min(width, height) / 240));
  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      let n = 0, l = 0, r = 0, ll = 0, rr = 0, lr = 0;
      for (let y = 4; y < height - 4; y += step) {
        for (let x = 4; x < width - 4; x += step) {
          const i = y * width + x, a = reference[i], c = b[i + dy * width + dx];
          l += a;
          r += c;
          ll += a * a;
          rr += c * c;
          lr += a * c;
          n++;
        }
      }
      const divisor = (ll - l * l / n) * (rr - r * r / n);
      if (divisor <= 0) continue;
      const correlation = (lr - l * r / n) / Math.sqrt(divisor);
      if (correlation > best.correlation) best = { dx, dy, correlation };
    }
  }
  return best;
}

// Use the final reference for membership even if a candidate moves a pixel
// across a boundary. Integer weights keep exact grey values on the boundary.
const luma = (d, i) => 2126 * d[i] + 7152 * d[i + 1] + 722 * d[i + 2];
function classify(data) {
  const groups = [8, 32, 128, 255].map(max => ({ max, pixels: 0 }));
  const membership = new Uint8Array(data.length / 4);
  for (let i = 0; i < membership.length; i++) {
    const y = luma(data, i * 4);
    let band = 0;
    while (y > groups[band].max * 10000) band++;
    groups[band].pixels++;
    membership[i] = band;
  }
  return { groups, membership };
}

function difference(a, b, { groups, membership }, name) {
  const bins = new Uint32Array(256);
  const absolute = groups.map(() => 0), bias = groups.map(() => 0);
  let total = 0, signed = 0;
  for (let i = 0; i < a.length; i += 4) {
    const band = membership[i / 4];
    bias[band] += luma(b, i) - luma(a, i);
    for (let c = i; c < i + 3; c++) {
      const delta = b[c] - a[c];
      signed += delta;
      total += Math.abs(delta);
      absolute[band] += Math.abs(delta);
      bins[Math.abs(delta)]++;
    }
  }
  for (const [i, group] of groups.entries()) {
    if (group.pixels) group[name] = {
      meanAbsolute: absolute[i] / (3 * group.pixels),
      lumaBias: bias[i] / (10000 * group.pixels),
    };
  }
  const count = a.length / 4 * 3;
  let p95 = 0, left = Math.ceil(.95 * count);
  while (left > bins[p95]) left -= bins[p95++];
  return { meanAbsolute: total / count, p95, signedMean: signed / count };
}

export function compareReference(dir, peer, half, final, repeat) {
  const report = readFileSync(join(dir, 'report.json'));
  const { width, height, captures, adapter, backend, eye, target, sun, energy, ambient, fov,
    contrast, exposure, filmic, luminanceShoulder, renderPercent } = JSON.parse(report);
  if (![width, height].every(n => Number.isInteger(n) && n >= 32 && n <= 8192) || width * height > 16777216) {
    throw new Error('Unsupported report dimensions');
  }
  if (!Array.isArray(captures)) throw new Error('Missing capture list in report.json');
  const size = { width, height };
  const result = { ...size, adapter, backend, eye, target, sun, energy, ambient, fov,
    contrast, exposure, filmic, luminanceShoulder, renderPercent, modes: {},
    sha256: { report: sha(report) }, rgb8: {}, offsets: {}, issues: [] };
  const files = new Map();
  const load = (name, file) => {
    const { dev, ino } = statSync(file, { bigint: true });
    const key = String(dev) + '/' + String(ino);
    if (files.has(key)) throw new Error(name + ' reuses the same file as ' + files.get(key));
    files.set(key, name);
    const image = readFrame(file, size);
    result.sha256[name] = image.hash;
    return image;
  };
  const reference = load('final', final);
  const match = edges(reference, width);
  const bands = classify(reference.data);
  function measure(name, file) {
    const image = load(name, file);
    const offset = alignment(match, image, size);
    result.offsets[name] = offset;
    // The unshadowed ambient control has much weaker edges than the two lit paths.
    const minimum = { half: .65, peer: .65, off: .25, probes: .5, contact: .5 }[name];
    if (offset.correlation < minimum || Math.max(Math.abs(offset.dx), Math.abs(offset.dy)) > 1) {
      result.issues.push(name + ' has weak or displaced edges. Check the camera and lighting');
    }
    const error = difference(reference.data, image.data, bands, name);
    if ((name === 'half' || name === 'peer') && !error.meanAbsolute) {
      result.issues.push(name + ' is identical to final. Check the source captures');
    }
    result.rgb8[name] = error;
    return error;
  }
  if (!reference.data.equals(load('repeat', repeat).data)) result.issues.push('Reference changed after stopping');
  const noise = measure('half', half);
  if (noise.meanAbsolute > 1 || noise.p95 > 3) result.issues.push('Half to final drift exceeds the SDR budget');
  measure('peer', peer);
  for (const name of ['off', 'probes', 'contact']) {
    const file = name + '.png';
    const rows = captures.filter(c => c.file === file);
    const { route, diffuseLight, diffuseLimited, sampling, sceneWidth, sceneHeight, occlusionTraced } = rows[0] ?? {};
    const modes = name === 'off' ? ['off'] : ['hardwareProbes', 'probes'];
    if (rows.length !== 1 || route || !modes.includes(diffuseLight) || occlusionTraced !== (name === 'contact') ||
        !['single', 'supersampled', 'shared', 'stock'].includes(sampling) ||
        ![sceneWidth, sceneHeight].every(n => Number.isInteger(n) && n > 0) ||
        (name === 'contact' && diffuseLight !== result.modes.probes.diffuseLight) ||
        (name !== 'off' && (sampling !== result.modes.off.sampling || sceneWidth !== result.modes.off.sceneWidth ||
          sceneHeight !== result.modes.off.sceneHeight))) {
      throw new Error('Need stationary off, probes and traced contact captures. Check ' + file);
    }
    result.modes[name] = { diffuseLight, diffuseLimited, occlusionTraced, sceneWidth, sceneHeight, sampling };
    measure(name, join(dir, file));
  }
  result.byReferenceLuma = bands.groups.filter(g => g.pixels);
  for (const g of result.byReferenceLuma) {
    // Signed contributions add to the full-frame gap, even in a tie.
    g.contactGap = (g.contact.meanAbsolute - g.peer.meanAbsolute) * g.pixels / (width * height);
  }
  return result;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const args = process.argv.slice(2);
    const json = args.at(-1) === '--json';
    if (json) args.pop();
    if (args.length === 1 && args[0] === '--help') console.log(usage);
    else {
      if (args.length !== 5) throw new Error(usage);
      const report = compareReference(...args);
      if (json) console.log(JSON.stringify(report, null, 2));
      else {
        console.log('Stationary display error in RGB8 codes against the final reference');
        console.table(report.rgb8);
        console.table(report.byReferenceLuma.map(({ max, pixels, peer, contact, contactGap }) => ({
          max, pixels, peer: peer.meanAbsolute, contact: contact.meanAbsolute, lumaBias: contact.lumaBias, contactGap,
        })));
        console.table(report.offsets);
        console.table(report.modes);
      }
      for (const issue of report.issues) console.error(issue);
      if (report.issues.length) process.exitCode = 2;
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
