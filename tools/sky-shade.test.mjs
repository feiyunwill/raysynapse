import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';

// Clouds of an open sky shade the sun and the moon. A program that adds this light somewhere has to ask for that shade, or a room
// under a closed deck gets the bounce of full sunshine. So every shader that names the light is in this list.
const folder = new URL('../engine/device/shaders/', import.meta.url), light = /frame\.radiance\.(rgb|xyz)/;
const known = {
  'air-light.slang': 'airSun() for fog, smoke and rain, which ask cloudSun()',
  'bounce.slang': 'cloudLeft',
  'diffuse.slang': 'UNDER_CLOUDS',
  'fog.slang': 'cloudSun(',
  'transport.slang': 'airSunShare(',
  'resolve-input.slang': 'a value for the resolve of a host',
  'atmosphere.slang': 'never with an open sky', 'forward.slang': 'never with an open sky', 'queries.slang': 'never with an open sky',
};

test('what the sun lights asks for the shade of clouds', () => {
  const read = (name) => readFileSync(new URL(name, folder), 'utf8'), named = readdirSync(folder).filter((name) => name.endsWith('.slang') && light.test(read(name)));
  assert.deepEqual(named.sort(), Object.keys(known).sort(), 'A shader that names the light of the sun is new or gone. See how it asks for the shade');
  for (const [name, word] of Object.entries(known)) if (!word.includes(' ')) assert.ok(read(name).includes(word), `${name} asks for the shade`);
  for (const name of ['fog-passes.slang', 'volume-light.slang', 'weather-rain.slang']) assert.ok(read(name).includes('airSun()') && read(name).includes('cloudSun('), `${name} asks for the shade`);
  const added = read('diffuse.slang').split('\n').filter((line) => /=frame\.radiance\.rgb\*/.test(line));
  assert.equal(added.length, 3, 'It finds the sun at the hits of rays');
  assert.ok(added.every((line) => line.includes('UNDER_CLOUDS(')), 'All of them stand under clouds');
  assert.match(read('ambient-occlusion.slang'), /light\+=direct UNDER_CLOUDS\(/);
});

test('a partially lit normal map keeps the full directional footprint and its shadow', () => {
  const shader = readFileSync(new URL('transport.slang', folder), 'utf8');
  const start = shader.indexOf('#define FILTER_VISIBLE_SUN');
  const end = shader.indexOf('#undef FILTER_VISIBLE_SUN', start);
  assert.ok(start > 0 && end > start);
  const path = shader.slice(start, end);
  assert.match(path, /float sunShare=1\.;/); // Shadow bypass, including a light meter.
  const contact = path.indexOf('open=min(open,traced');
  const visibility = path.indexOf('sunShare=open;');
  const filter = path.indexOf('if(sunShare!=0. &&');
  assert.ok(contact > 0 && contact < visibility && visibility < filter);
  assert.match(path.slice(filter), /direct=key\*keyFootprint\([^;]+\)\*sunShare;/);
  const mesh = readFileSync(new URL('mesh.slang', folder), 'utf8');
  const footprint = mesh.slice(mesh.indexOf('float3 keyFootprint(')).split('return sum')[0];
  assert.match(footprint, /const int dim=5;/);
  const option = mesh.slice(mesh.lastIndexOf('float3 keyFootprint(')).split('\n}')[0];
  assert.match(option, /if\(all\(extent<=.68\)\)\s+return integrateSun<3>/);
  assert.match(option, /return integrateSun<5>\(s,a,normal,tangent,st,du,dv,/);
  assert.match(footprint, /normalMap\.SampleGrad\(/);
  assert.match(footprint, /orm\.SampleGrad\(/);
});

test('sky recovery requires a confirmed blocker and preserves the lamp and lock lanes', () => {
  const read = name => readFileSync(new URL(name, folder), 'utf8');
  assert.match(read('../CMakeLists.txt'), /option\(RAYSYNAPSE_EXPERIMENTAL_SKY_HISTORY "[^"]+" OFF\)/);
  assert.match(read('../compile.cmake'), /RAYSYNAPSE_EXPERIMENTAL_SKY_HISTORY AND shaderTarget STREQUAL "dxil" AND\s+NOT RAYSYNAPSE_EXPERIMENTAL_PANEL_GI/);
  const driver = read('../d3d12/transport.cpp');
  assert.match(driver, /atPoints.probes && samples == 1 && frame.finishBloom.w >= 8 && frame.finishBloom.w < 12 &&\s+frame.reserved\[0\].w == 0 && !reflecting\)\s+constants.view.temporal.z = 1/);
  const point = read('light-points.slang');
  assert.match(point, /occlusion.temporal.z>0\..*pointData\[base\+3u\]==0u/);
  assert.match(point, /if\(id<miss-1u && gap>0\. && original>0\.\)/);
  assert.match(point, /all\(code.xyz==0u\)\) code.x=f32tof16\(blocked\)/);
  const grid = read('diffuse-grid.slang');
  assert.match(grid, /if\(GRID\[base\+3u\]==0u\)[^}]+hue&=0xff000000u/);
  assert.match(grid, /float corrected=fieldBend\(.*\)\.w;/);
  assert.match(read('transport.slang'), /blockedSky>0\. && !widened && a.surface.w==0\.[^;]+o.motion.z!=-2\.[^;]+o.hdr.a=-min\(blockedSky,65000\.\)/);
});

test('a negative sky estimate survives packing and never enters colour feedback', () => {
  const temporal = readFileSync(new URL('temporal.slang', folder), 'utf8');
  assert.match(temporal, /clamp\(v,float4\(0\.,0\.,-65000\.,-65000\.\),65000\.\)/);
  assert.match(temporal, /if\(prior.x<=1\.\) priorSky\+=w\*max\(0\.,-prior.z\)\*exposureRatio/);
  assert.match(temporal, /if\(result.detail.x>1\.\) result.detail.z=surround;\s+else if\(separateSky && support>\.999 && !contour && !open/);
  const resolve = readFileSync(new URL('resolve.slang', folder), 'utf8');
  const history = resolve.indexOf('o.history=float4(value,storedDepth)');
  const correction = resolve.indexOf('if(blockedSky>0. && !programPixel)');
  const optics = resolve.indexOf('if(!programPixel && opticsActive())');
  assert.ok(history > 0 && history < correction && correction < optics);
  assert.match(resolve.slice(correction, optics), /value\*=saturate\(1\.-blockedSky/);
});
