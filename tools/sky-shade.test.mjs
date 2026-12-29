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
