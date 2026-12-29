// SPDX-License-Identifier: MIT
// Check captures from the engine/device/vulkan test executables in a fresh directory.
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { PNG } from 'pngjs';

function checkPixel(image, x, y, expected, label, limit = 2) {
  const index = 4 * (y * image.width + x);
  const pixel = image.data.subarray(index, index + 4);
  if (expected.some((value, i) => Math.abs(pixel[i] - value) > limit))
    throw new Error(`${image.path} ${label} at (${x},${y}) expected ${expected} ±${limit}, got ${[...pixel]}`);
}

// Pixel centres nearest the authored positions in the orthographic view.
// The 2×2 texture is bilinearly filtered. Its dark channels can pick up a
// little of the next texel, especially in the half-size HUD view.
function checkCards(image, left = 0, top = 0, width = image.width, height = image.height) {
  const at = (x, y, ...args) => checkPixel(image, left + Math.floor((width + x * height) / 2),
    top + Math.floor((1 - y) * height / 2), ...args);
  const clear = [6, 9, 13, 255];
  at(0, .9, clear, 'clear');
  at(.86, .215, clear, 'cutout');
  at(-.32, .08, [184, 111, 58, 255], 'lit foreground in front of the strip');
  at(0, .08, [3, 98, 100, 255], 'half-transparent cyan over clear');
  at(-.86, .435, [188, 0, 0, 255], 'left card', 35);
  at(.34, .215, [188, 0, 0, 255], 'upper left', 35);
  at(.34, -.435, [0, 0, 188, 255], 'lower left', 35);
  at(.86, -.435, [188, 188, 0, 255], 'lower right', 35);
}

function compare(a, b, limit) {
  let worst = 0, index = 0;
  for (let i = 0; i < a.data.length; ++i) {
    const error = Math.abs(a.data[i] - b.data[i]);
    if (error > worst) {
      worst = error;
      index = i;
    }
  }
  if (worst > limit) {
    const x = Math.floor(index / 4) % a.width, y = Math.floor(index / (4 * a.width));
    throw new Error(`${a.path} vs ${b.path} at (${x},${y}) ${'RGBA'[index % 4]} differed by ${worst}, limit ${limit}`);
  }
  return worst;
}

function forward(folder, load) {
  const first = load('forward');
  checkCards(first);
  checkCards(load('resized', 301, 221));
  for (const name of ['culled', 'restored', 'rejected']) compare(first, load(name), 0);
  const hud = load('hud');
  checkCards(hud, 16, 32, 192, 128);
  checkPixel(hud, 8, 8, [0, 0, 0, 255], 'HUD clear');
  checkPixel(hud, 232, 40, [51, 102, 153, 255], 'HUD rectangle');
  checkPixel(hud, 280, 96, [145, 79, 191, 255], 'sRGB sprite');
  compare(hud, load('hud-retained'), 0);
  if (existsSync(join(folder, 'stale.png'))) throw new Error(`Unexpected stale capture in ${folder}`);
  if (['maps', 'maps-rejected', 'maps-restored'].some(name => existsSync(join(folder, name + '.png')))) {
    const maps = load('maps');
    checkPixel(maps, 302, 100, [0, 188, 0, 255], 'replacement over the hole');
    compare(maps, load('maps-rejected'), 0);
    compare(first, load('maps-restored'), 0);
  } else console.log(`${folder} skipped material maps (build with ENGINE_MATERIAL_MAPS=ON to check them)`);
}

// For this camera the orange blocker projects to 4440 pixels and moves 11.4 pixels right.
function blocker(image) {
  let count = 0, sum = 0;
  for (let i = 0; i < image.data.length; i += 4) {
    const r = image.data[i], g = image.data[i + 1], b = image.data[i + 2];
    if (r > 120 && r > 1.5 * g && r > 1.5 * b) {
      count++;
      sum += (i / 4) % image.width + .5;
    }
  }
  if (count < 4000 || count > 4800) throw new Error(`${image.path} unexpected blocker area ${count}`);
  return sum / count;
}

function pipeline(load) {
  let single;
  for (const profile of ['stock', 'photo', 'photo4', 'motion']) {
    const get = (shot, ...size) => load(`pipeline-${profile}-${shot}`, ...size);
    const off = get('off'), on = get('on'), start = get('start'), move = get('move');
    compare(start, get('reset'), 0);
    compare(on, get('restored'), 0);
    const resized = get('resized', 307, 209);
    // The blocker is .65 m in front of the receiver. Its shadow moves left by .65 m.
    const green = (image, x, y) => image.data[4 * (y * image.width + x) + 1];
    for (const image of [on, resized]) {
      const { width, height } = image;
      const x = Math.floor(width / 2 - height * .25 / 3), y = Math.floor(height / 2 + height * .0625 / 3);
      if (green(image, x, y) + 35 > green(image, x - 60, y))
        throw new Error(`${image.path} missing shadow at (${x},${y})`);
    }
    if (green(off, 171, 133) - green(on, 171, 133) < 35 ||
        Math.abs(green(off, 111, 133) - green(on, 111, 133)) > 2)
      throw new Error(`${on.path} disabling shadows must brighten only the covered patch`);
    const initial = blocker(start), distance = blocker(move) - initial;
    if (Math.abs(initial - 235.6) > 2 || Math.abs(distance - 11.4) > 2)
      throw new Error(`${move.path} unexpected blocker motion from x=${initial} by ${distance} pixels`);
    if (profile === 'photo') single = on;
    if (profile === 'photo4') {
      let changed = 0;
      for (let y = 65; y < 171; ++y)
        for (let x = 196; x < 280; ++x)
          if (Math.abs(green(on, x, y) - green(single, x, y)) > 4) changed++;
      if (changed < 100) throw new Error(`${on.path} 4x sampling changed only ${changed} foreground pixels`);
    }
  }
  const cutout = load('pipeline-cutout-on');
  const ordinary = load('pipeline-cutout-off');
  // Uniform grey can cancel the magenta tint while erasing every hole.
  checkPixel(cutout, 44, 64, [188, 188, 188, 255], 'white stripe');
  checkPixel(cutout, 77, 64, [0, 0, 0, 255], 'cutout hole');
  compare(cutout, load('pipeline-separate'), 0);
  // The cutout's hidden colour is magenta. Premultiplied filtering should
  // remove the tint from the surviving white stripes above the transparent pair.
  let corrected = 0;
  for (let x = 40; x < 340; ++x) {
    const i = 4 * (64 * ordinary.width + x);
    if (ordinary.data[i] - ordinary.data[i + 1] > 8 &&
        cutout.data[i] > 120 && Math.abs(cutout.data[i] - cutout.data[i + 1]) < 3) ++corrected;
  }
  if (corrected < 40) throw new Error(`${cutout.path} lost cutout filtering, only ${corrected} corrected pixels`);
  const center = 4 * (128 * cutout.width + 192);
  const [red, green] = cutout.data.subarray(center, center + 2);
  if (red <= green + 20 || green < 20) throw new Error(`${cutout.path} missing ordered red over green`);
  const off = load('pipeline-joint-off'), on = load('pipeline-joint-on');
  compare(off, load('pipeline-joint-reset'), 0);
  let changed = 0;
  for (let y = 52; y < 200; ++y)
    for (let x = 48; x < 160; ++x) {
      const i = 4 * (y * on.width + x);
      if (Math.abs(on.data[i] - off.data[i]) > 4) ++changed;
    }
  if (changed < 1000) throw new Error(`${on.path} joint filtering changed only ${changed} receiver pixels`);
}

function state(folder, load) {
  const get = name => load('state-' + name, 288, 192);
  const initial = get('initial'), edited = get('edited'), msaa = get('msaa');
  // The unlit white triangle moves 1.5 m, or 96 pixels, to the right.
  const white = (image, x, y) => {
    const index = 4 * (y * image.width + x);
    const [r, g, b, a] = image.data.subarray(index, index + 4);
    if (r < 120 || Math.abs(g - r) > 2 || Math.abs(b - r) > 2 || a !== 255)
      throw new Error(`${image.path} expected a bright neutral triangle at (${x},${y})`);
  };
  const clear = [0, 0, 0, 255];
  white(initial, 96, 96);
  checkPixel(initial, 192, 96, clear, 'unoccupied destination');
  for (const image of [edited, msaa]) {
    white(image, 192, 96);
    checkPixel(image, 96, 96, clear, 'vacated position');
  }
  let coverage = 0;
  for (let i = 0; i < msaa.data.length; i += 4)
    if (Math.abs(msaa.data[i] - edited.data[i]) > 4) ++coverage;
  if (coverage < 80) throw new Error(`${msaa.path} 4x profile affected only ${coverage} pixels`);
  for (const name of ['rejected', 'restored', 'recreated', 'single']) compare(edited, get(name), 0);
  const hud = get('hud');
  white(hud, 192, 96);
  white(hud, 104, 56);
  checkPixel(hud, 56, 56, clear, 'feed background');
  checkPixel(hud, 32, 144, [51, 102, 153, 255], 'pipeline HUD rectangle');
  compare(hud, get('retained'), 0);
  if (['green', 'enabled', 'disabled', 'reset'].some(name => existsSync(join(folder, 'state-' + name + '.png')))) {
    const green = get('green');
    const index = 4 * (96 * green.width + 192);
    const [r, g, b] = green.data.subarray(index, index + 3);
    if (g < 120 || r + 60 > g || b + 60 > g) throw new Error(`${green.path} missing green map`);
    compare(green, get('enabled'), 0);
    for (const name of ['disabled', 'reset']) compare(edited, get(name), 0);
  } else console.log(`${folder} skipped pipeline material versions`);
}

function pages(load) {
  const get = name => load('page-' + name);
  const off = get('off'), on = get('on'), hard = get('hard'), moved = get('moved');
  // Both planes are .65 m in front of the receiver. Project each shadow
  // independently of the page scheduler and of the backend's light transform.
  const patch = (image, x, y, shaded) => {
    const u = Math.floor(image.width / 2 + x * image.height / 3);
    const v = Math.floor(image.height / 2 - y * image.height / 3);
    const i = 4 * (v * image.width + u);
    const [r, g, b] = image.data.subarray(i, i + 3);
    if (Math.abs(r - g) > 4 || Math.abs(b - g) > 4 || (shaded ? g > 105 || g < 30 : g < 125))
      throw new Error(`${image.path} expected ${shaded ? 'shadow' : 'light'} at (${u},${v}), got ${r},${g},${b}`);
  };
  for (const image of [on, hard, load('page-resized', 307, 209)]) {
    patch(image, -.25, -.0625, true);
    patch(image, .5, -.6125, true);
    patch(image, -1.45, -.0625, false);
  }
  patch(off, -.25, -.0625, false);
  patch(off, .5, -.6125, false);
  const split = get('split');
  patch(split, -.75, -.0625, true);
  patch(split, .5, -.6125, true);
  patch(moved, -1.45, -.0625, true);
  patch(moved, -.25, -.0625, false);
  patch(moved, .5, -.6125, true);
  compare(moved, get('full'), 0);
  compare(off, get('clear'), 0);
  for (const name of ['cached', 'restored', 'recovered']) compare(on, get(name), 0);
  let edges = 0;
  for (let i = 1; i < on.data.length; i += 4)
    if (Math.abs(on.data[i] - hard.data[i]) > 4) ++edges;
  if (edges < 20) throw new Error(`${hard.path} hard filtering affected only ${edges} pixels`);
}

function sky(load) {
  const get = name => load('sky-' + name, 288, 192);
  const panorama = get('panorama'), off = get('off'), turned = get('turned');
  const rgb = (image, x, y) => {
    const i = 4 * (y * image.width + x);
    return image.data.subarray(i, i + 3);
  };
  const dominant = (image, x, y, channel) => {
    const pixel = rgb(image, x, y);
    if (pixel[channel] < 140 || pixel.some((v, i) => i !== channel && v + 60 > pixel[channel]))
      throw new Error(`${image.path} unexpected panorama at (${x},${y}) got ${pixel.join(',')}`);
  };
  dominant(panorama, 144, 16, 2);
  dominant(panorama, 144, 176, 0);
  dominant(turned, 144, 96, 1);
  if (Math.max(...rgb(panorama, 144, 96)) < 60) throw new Error(`${panorama.path} no baked environment light`);
  for (const y of [16, 96, 176]) checkPixel(off, 144, y, [0, 0, 0, 255], 'environmentScale zero');
  for (const name of ['restored', 'reversed']) compare(panorama, get(name), 0);
  const day = get('air-day'), night = get('air-night');
  const [red, , blue] = rgb(day, 144, 16);
  if (blue < red + 12 || blue < rgb(night, 144, 16)[2] + 30 ||
      rgb(day, 144, 96)[1] < rgb(night, 144, 96)[1] + 30)
    throw new Error(`${day.path} expected a blue sky and sunlit receiver above the night levels`);
  compare(day, get('air-restored'), 0);
}

function outputPass(load) {
  const get = name => load('output-' + name, 288, 192);
  const manual = get('manual'), auto = get('auto'), resized = load('output-resized', 253, 171);
  // An unlit 0.5 cd/m² plane. Manual gain, then ISO 100 at EV 2,
  // then the same metered scene with one stop of positive compensation.
  for (const [image, gain] of [[manual, 1], [auto, 1 / 4.8], [resized, 1 / 2.4]]) {
    const linear = .5 * gain / (1 + .5 * gain);
    const level = Math.round(255 * (1.055 * linear ** (1 / 2.4) - .055));
    for (const [x, y] of [[2, 2], [120, 80], [250, 168]])
      checkPixel(image, x, y, [level, level, level, 255], 'metered plane');
  }
  compare(manual, get('restored'), 0);
  compare(auto, get('independent'), 0);
  const edge = get('edge'), sharp = get('sharpen'), bloom = get('bloom');
  compare(edge, get('reset'), 0);
  const layers = get('layers'), focus = get('focus');
  checkPixel(layers, 48, 96, [42, 50, 82, 255], 'single layer');
  checkPixel(layers, 177, 88, [54, 80, 144, 255], 'overlapping layers');
  let sharpened = 0, glow = 0, spread = 0;
  for (let i = 0; i < edge.data.length; i += 4) {
    if (Math.abs(edge.data[i] - sharp.data[i]) > 2) ++sharpened;
    if (edge.data[i] < 170 && bloom.data[i] - edge.data[i] > 2) ++glow;
    if (edge.data[i] < 170 && focus.data[i] - edge.data[i] > 4) ++spread;
  }
  if (sharpened < 80) throw new Error(`${sharp.path} sharpening changed only ${sharpened} pixels`);
  if (glow < 150) throw new Error(`${bloom.path} pyramid glow reached only ${glow} background pixels`);
  if (spread < 100) throw new Error(`${focus.path} defocused foreground spread over only ${spread} pixels`);
}

function deformation(load) {
  const get = name => load('deform-' + name, 288, 192);
  const rest = get('bend-rest'), moved = get('reference');
  // The lower edge moves 24 pixels and the upper edge stays put.
  const orange = [181, 73, 38, 255], clear = [0, 0, 0, 255];
  for (const image of [rest, moved]) {
    checkPixel(image, 77, 96, [165, 165, 165, 255], 'unchanged static mesh');
    checkPixel(image, 134, 54, orange, 'fixed upper edge');
    checkPixel(image, 230, 54, clear, 'outside upper edge');
  }
  checkPixel(rest, 134, 137, orange, 'resting left edge');
  checkPixel(rest, 230, 137, clear, 'outside resting right edge');
  checkPixel(moved, 134, 137, clear, 'vacated left edge');
  checkPixel(moved, 230, 137, orange, 'moved right edge');
  for (const name of ['bend-moved', 'skin-moved']) compare(moved, get(name), 0);
  for (const name of ['bend-reset', 'skin-rest', 'skin-reset']) compare(rest, get(name), 0);
}

function occlusion(load) {
  for (const profile of ['ambient', 'ambient4', 'contact']) {
    const get = name => load(`occlusion-${profile}-${name}`);
    const off = get('off'), on = get('on');
    compare(off, get('reset'), 0);
    // The projected blocker spans x=179 to 227. A low sun moves its shadow
    // left by 26 pixels. Ambient light also falls near the exposed edge.
    let darker = 0;
    for (let y = 90; y < 145; ++y)
      for (let x = 152; x < 178; ++x) {
        const i = 4 * (y * on.width + x) + 1;
        if (off.data[i] - on.data[i] > 4) ++darker;
      }
    if (darker < 70) throw new Error(`${on.path} only ${darker} receiver pixels darkened`);
    const control = 4 * (120 * on.width + 90);
    if (off.data[control] < 100 || Math.abs(off.data[control] - on.data[control]) > 2)
      throw new Error(`${on.path} altered the distant receiver`);
  }
}

function check(folder) {
  const images = new Map();
  function load(name, width = 384, height = 256) {
    const path = join(folder, name + '.png');
    const image = PNG.sync.read(readFileSync(path));
    if (image.width !== width || image.height !== height)
      throw new Error(`${path} expected ${width}×${height}, got ${image.width}×${image.height}`);
    image.path = path;
    images.set(name, image);
    return image;
  }
  if (existsSync(join(folder, 'forward.png'))) forward(folder, load);
  if (existsSync(join(folder, 'pipeline-stock-off.png'))) pipeline(load);
  if (existsSync(join(folder, 'state-initial.png'))) state(folder, load);
  if (existsSync(join(folder, 'page-off.png'))) pages(load);
  if (existsSync(join(folder, 'sky-panorama.png'))) sky(load);
  if (existsSync(join(folder, 'output-manual.png'))) outputPass(load);
  if (existsSync(join(folder, 'deform-reference.png'))) deformation(load);
  if (existsSync(join(folder, 'occlusion-ambient-off.png'))) occlusion(load);
  if (!images.size) throw new Error(`No Vulkan parity captures in ${folder}`);
  console.log(`${folder} passed ${images.size} image checks, exact repeat and recovery`);
  return images;
}

try {
  const [candidate, reference, extra] = process.argv.slice(2);
  if (!candidate || extra || (reference && resolve(candidate) === resolve(reference)))
    throw new Error('Use node tests/vulkan-images.mjs <vulkan-folder> [d3d12-folder] with separate captures');
  const actual = check(candidate);
  if (reference) {
    const expected = check(reference);
    if (expected.size !== actual.size || [...actual.keys()].some(name => !expected.has(name)))
      throw new Error('Match the captured tests and ENGINE_MATERIAL_MAPS in the two builds');
    let worst = 0;
    for (const [name, image] of actual) worst = Math.max(worst, compare(image, expected.get(name), 2));
    console.log(`Compared all RGBA channels in ${actual.size} image pairs. Maximum difference ${worst}/255.`);
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
