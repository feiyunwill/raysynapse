// SPDX-License-Identifier: MIT
// check.mjs --clusters: models drawn from clusters by kit-check --clusters (clusters.hpp), against the same frame
// with every triangle. Limits chosen before the first run, in 8-bit codes of blocks of 8 by 8 pixels:
//  - at most 1% of the blocks differ by more than 2 codes, and none by more than 16;
//  - no more blocks differ than with detail levels;
// Changed after the first run: the shots had one sample for each pixel, where leaves flip whole pixels whatever
// draws them (1.18% with clusters, 1.06% with detail levels). They are temporal now, as in the comparison scenes.
//  - with room for a quarter of the models, and with a file that cannot be read, nothing is left out: the models
//    cover at least 90% of the pixels that they cover whole. The first limit, 5% of the blocks and 40 codes,
//    measured how coarse the leaves are (9.04%, up to 43.2, without a hole).
//  - a board whose images stream looks as it does with the images in its pack: at most .1% of the pixels differ by more
//    than 2 codes. Without its file it is there and blurred. Blocks do not show that, for their average stays.
//  - of a crowd that comes into view at once each model covers at least 90% of its pixels, 2 and 12 frames later. The
//    graphics card counts what a frame needs, and the first counts come back three frames later. `full` does not count
//    here: it also stands for a shadow, and at this detail one can lack a caster for some frames.
//  - what stands in the way is named, and what the browser still compiles draws from detail levels meanwhile.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { PNG } from 'pngjs';

export function checkClusters(dir, web) {
  const { states, loaded } = JSON.parse(readFileSync(join(dir, 'clusters.json'), 'utf8'));
  const image = (name) => PNG.sync.read(readFileSync(join(dir, `${name}.png`)));
  const compare = (a, b) => {
    const x = image(a), y = image(b), wide = x.width >> 3, high = x.height >> 3;
    let over = 0, most = 0, lit = 0;
    for (let v = 0; v < high; ++v) for (let u = 0; u < wide; ++u) {
      const sum = [0, 0, 0];
      for (let j = 0; j < 8; ++j) for (let i = 0; i < 8; ++i) for (let k = 0; k < 3; ++k) {
        const at = 4 * ((8 * v + j) * x.width + 8 * u + i) + k;
        sum[k] += x.data[at] - y.data[at];
        lit += k === 1 && y.data[at] > 40 ? 1 : 0;
      }
      const apart = Math.max(...sum.map(Math.abs)) / 64;
      most = Math.max(most, apart);
      over += apart > 2 ? 1 : 0;
    }
    assert(lit > 50000, `${b}: only ${lit} lit pixels`);
    return { share: (100 * over) / (wide * high), most };
  };
  const failures = [], line = ({ share, most }) => `${share.toFixed(2)}% up to ${most.toFixed(1)}`;
  const near = (name, full, levels) => {
    const ours = compare(name, full), theirs = compare(levels, full);
    console.log(`${name.padEnd(8)} clusters ${line(ours)}, detail levels ${line(theirs)}`);
    if (ours.share > 1 || ours.most > 16) failures.push(`${name} strays from every triangle: ${line(ours)}`);
    if (ours.share > theirs.share + .05) failures.push(`${name} strays more than detail levels: ${line(ours)}, not ${line(theirs)}`);
  };
  for (const name of ['still', 'far', 'wind', 'moving', 'cutaway', 'smoke', 'skin', 'air', 'cuts', 'reveal', 'stir', 'doors', 'turn']) {
    const { technique, reason, draws, used, missing, full, without } = states[name];
    // Added before the first run with memory that a browser gives a frame or two later.
    if (without > (web ? 3 : 0)) failures.push(`${name} waited ${without} frames for its clusters`);
    if (technique !== 'clusters' || reason || draws !== (['reveal', 'stir'].includes(name) ? 96 : 24) || !used || missing || full) failures.push(`${name}: ${JSON.stringify(states[name])}`);
    if (states[`${name}-full`].technique !== 'off') failures.push(`${name}-full: ${JSON.stringify(states[`${name}-full`])}`);
    near(name, `${name}-full`, `${name}-levels`);
  }
  // Models and objects that come while the game runs, more than any buffer had room for.
  {
    const { technique, reason, draws, used, missing, waiting, full } = states.crowd, apart = compare('crowd', 'crowd-start');
    console.log(`crowd    ${line(apart)} beside the same crowd from the start, ${draws} draws`);
    if (technique !== 'clusters' || reason || draws < 8193 || draws !== states['crowd-start'].draws || !used || missing || waiting || full) failures.push(`crowd: ${JSON.stringify(states.crowd)}`);
    if (apart.share > .1) failures.push(`crowd is not the picture of the same crowd from the start: ${line(apart)}`);
  }
  // The grid of Check::fill, from above.
  for (const how of ['wall', 'cut', 'added']) for (const after of [2, 12]) {
    const name = `crowd-${how}-${after}`, ours = image(name), full = image(`${name}-full`), { width, height } = full;
    const scale = height / 2 / Math.tan(.4) / 16.5, half = .92 * scale, shares = [];
    const lit = ({ data }, at) => Math.max(data[at], data[at + 1]) > data[at + 2] + 12;
    for (let k = 0; k < 50; ++k) {
      const x = width / 2 + 2.4 * scale * (k % 10 - 4.5), y = height / 2 + 2.4 * scale * (Math.floor(k / 10) - 2);
      let there = 0, same = 0;
      for (let v = Math.round(y - half); v < y + half; ++v) for (let u = Math.round(x - half); u < x + half; ++u) {
        const at = 4 * (v * width + u);
        if (lit(full, at)) ++there, same += lit(ours, at) ? 1 : 0;
      }
      assert(there > 500, `${name}-full does not show model ${k}`);
      shares.push(same / there);
    }
    const low = shares.filter((share) => share < .9).length, state = states[name];
    console.log(`${name.padEnd(14)} ${low} of 50 models cover less than 90%, the least ${(100 * Math.min(...shares)).toFixed(1)}%, ${state.coarser.toFixed(1)} times the error`);
    if (low) failures.push(`${name}: ${low} models lack something: ${JSON.stringify(state)}`);
  }
  const expect = (name, technique, reason) => {
    const state = states[name];
    if (state.technique !== technique || !state.reason.includes(reason) || (!reason && state.reason)) failures.push(`${name}: ${JSON.stringify(state)}`);
  };
  const hole = compare('cutaway-full', 'still-full');
  if (hole.share < 1) failures.push(`The holes of Effects::cutaways open nothing: ${line(hole)}`);
  // The holes, the smoke, the skin and the air must be there, or the shots above show nothing.
  for (const name of ['cuts', 'smoke', 'skin', 'air']) {
    const apart = compare(`${name}-full`, 'still-full');
    if (apart.share < 1) failures.push(`${name} changes nothing: ${line(apart)}`);
  }
  expect('no-pages', 'levels', 'Quality::shadowPages');
  expect('late-0', 'levels', 'No model in the scene has clusters');
  assert.equal(states['late-0'].working, 0, 'A scene without clusters takes memory for them');
  if (loaded.technique !== 'levels' || !loaded.reason.includes('No frame has drawn')) failures.push(`Just loaded: ${JSON.stringify(loaded)}`);
  if (web) expect('late-1', 'levels', 'still compiling');
  else expect('late-1', 'clusters', '');
  expect('late-2', 'clusters', '');
  near('late-2', 'still-full', 'still-levels');
  // The same for models that join behind a wall. When it goes away, a shadow page that had left out what nobody saw needs
  // more triangles than its list has room for. It must get coarser then and not lose a part. So must that of `stir`.
  expect('joined-2', 'clusters', '');
  near('joined-2', 'reveal-full', 'reveal-levels');
  // Models that leave and come back take each other's room. A render target has its own depth to test against, also
  // in a frame that draws the window too.
  for (const name of ['target', 'beside', 'shown', 'reload']) {
    expect(name, 'clusters', '');
    if (states[name].draws !== 24 || states[name].missing) failures.push(`${name}: ${JSON.stringify(states[name])}`);
    near(name, 'still-full', 'still-levels');
    const same = compare(name, 'still');
    if (same.share > .1) failures.push(`${name} is not the picture of the same scene in one piece: ${line(same)}`);
  }
  // A solid surface whose shader shows the scene behind it neither hides a piece nor changes the picture.
  expect('sheet', 'clusters', '');
  const seen = compare('sheet', 'still');
  console.log(`sheet    ${line(seen)}`);
  if (states.sheet.missing || seen.share > .1) failures.push(`sheet is not the picture without it: ${line(seen)}`);
  // Nor does a host shader that changes nothing, on glass and on cloth.
  const kept = compare('kept', 'lobes'), dressed = compare('lobes', 'still');
  for (const name of ['lobes', 'kept']) expect(name, 'clusters', '');
  console.log(`kept     ${line(kept)}`);
  if (dressed.share < 1) failures.push(`lobes changes nothing: ${line(dressed)}`);
  if (states.kept.missing || kept.share > 0 || kept.most > .5) failures.push(`kept is not the picture of the stock surface: ${line(kept)}`);
  // With less memory than the models take. After a jump to another place it holds what shows there, shadows too, and
  // where even that is too much it draws all of the scene with less detail.
  for (const name of ['stream', 'tight']) {
    const { used, waiting, missing } = states[name];
    expect(name, 'clusters', '');
    if (missing || used > (name === 'stream' ? 3 : 1) * 2 ** 20 || (name === 'stream') !== !waiting) failures.push(`${name}: ${JSON.stringify(states[name])}`);
  }
  const there = compare('stream', 'far'), tight = compare('tight', 'still-full');
  console.log(`stream   ${line(there)} beside the whole model, tight ${line(tight)}`);
  if (there.share > .1) failures.push(`stream is not the picture with the whole model: ${line(there)}`);
  const covers = (name) => { // Brown and green pixels. The sky and the ground have more blue.
    const { data } = image(name);
    let count = 0;
    for (let i = 0; i < data.length; i += 4) count += Math.max(data[i], data[i + 1]) > data[i + 2] + 12 ? 1 : 0;
    return count;
  };
  for (const name of ['tight', 'lost', 'light']) {
    const share = covers(name) / covers('still-full');
    console.log(`${name.padEnd(8)} covers ${(100 * share).toFixed(1)}% of what the whole models do`);
    if (!(share > .9)) failures.push(`${name} leaves something out: it covers ${(100 * share).toFixed(1)}%`);
  }
  // The same from files, and one that cannot be read. The pack then holds hardly more than the simplest version.
  // `host` reads from a server that only sends whole files.
  for (const name of ['disk', 'host']) {
    expect(name, 'clusters', '');
    const { waiting, failed, used } = states[name], apart = compare(name, 'far');
    if (waiting || failed || used > 3 * 2 ** 20) failures.push(`${name}: ${JSON.stringify(states[name])}`);
    console.log(`${name.padEnd(8)} ${line(apart)} beside the whole model`);
    if (apart.share > .1) failures.push(`${name} is not the picture with the whole model: ${line(apart)}`);
  }
  if (!states.lost.failed || !states.lost.error.includes('No such file')) failures.push(`lost: ${JSON.stringify(states.lost)}`);
  expect('light', 'off', '');
  const lost = compare('lost', 'still-full'), light = compare('light', 'still-full');
  console.log(`lost     ${line(lost)} from every triangle, light ${line(light)}`);
  const pixels = (a, b, slack = 2) => {
    const x = image(a).data, y = image(b).data;
    let over = 0, most = 0;
    for (let i = 0; i < x.length; i += 4) {
      const apart = Math.max(...[0, 1, 2].map((k) => Math.abs(x[i + k] - y[i + k])));
      most = Math.max(most, apart);
      over += apart > slack ? 1 : 0;
    }
    return { share: (400 * over) / x.length, most };
  };
  for (const name of ['board-disk', 'board-host', 'board-lost']) {
    const { images } = states[name], apart = pixels(name, 'board');
    console.log(`${name.padEnd(10)} ${line(apart)} of the pixels beside images in the pack, ${(images.used / 2 ** 20).toFixed(1)} MiB`);
    if (name === 'board-lost') {
      if (images.images !== 3 || images.waiting !== 3 || !images.failed || !images.error.includes('No such file')) failures.push(`${name}: ${JSON.stringify(images)}`);
      const share = covers(name) / covers('board');
      if (!(share > .95) || apart.share < 1) failures.push(`${name} covers ${(100 * share).toFixed(1)}% and differs by ${line(apart)}`);
    } else {
      if (images.images !== 3 || images.waiting || images.failed || images.error || images.used < 1.3 * 2 ** 20) failures.push(`${name}: ${JSON.stringify(images)}`);
      if (apart.share > .1) failures.push(`${name} is not the picture with the images in the pack: ${line(apart)}`);
    }
  }
  // A door that opens or a fast turn leaves no hole, whether the frame before looked for hidden pieces or not. Direct3D 12
  // always looks. The last three frames open one door each and a browser goes without a look in one of three. Two runs of
  // the turn that look in every frame differ by 1 of 255 in some 50 pixels, so there that much may stay.
  for (const name of ['doors', 'turn']) {
    const shots = [0, 1, 2].map((i) => `${name}-rest-${i}`), rested = shots.filter((shot) => states[shot].rested);
    for (const shot of shots) {
      const apart = pixels(shot, name, 0), { skipped } = states[shot];
      console.log(`${shot} ${skipped} frames without a second look, ${line(apart)} of the pixels differ`);
      if (web ? skipped < 5 : skipped) failures.push(`${shot} went without a second look ${skipped} times`);
      if (apart.most > (name === 'turn' ? 1 : 0)) failures.push(`${shot} is not the picture with every look: ${line(apart)}`);
    }
    if (web && rested.length !== 1) failures.push(`${name}: ${rested.length} pictures of three come from a frame without a second look`);
  }
  // A view that rests must not go on resting after a cut, nor after a quick turn to where much is hidden. Where that has no
  // clusters it must look in the frames in which it comes into view.
  for (const name of ['jump', 'swing', 'swing-plain'])
    if (web && (states[name].skipped < 8 || states[name].skippedLater))
      failures.push(`${name} went without a second look ${states[name].skipped} times, ${states[name].skippedLater} of them in its new place`);
  // Nothing is hidden in `far`. The others stand in the same place, but their pieces come and go. Without a look a frame
  // would ask for hidden pieces too, and what shows would wait a second for their room.
  if (web && !states.far.skipped) failures.push('far looked for hidden pieces in every frame');
  for (const name of ['stream', 'disk', 'host'])
    if (states[name].skipped) failures.push(`${name} went without a second look ${states[name].skipped} times while its pieces came and went`);
  if (states.board.images.images) failures.push(`board: ${JSON.stringify(states.board.images)}`);
  // Shadow pages that detail levels filled meanwhile must not stay.
  const late = compare('late-2', 'still');
  if (late.share > .1) failures.push(`late-2 is not the picture of a scene that starts with clusters: ${line(late)}`);
  assert.equal(failures.length, 0, `\n${failures.join('\n')}`);
  console.log('clusters: passed');
}
