import {readFileSync} from 'node:fs';

const {version, repository} = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
const repo = repository.replace(/^github:/, 'https://github.com/');
// How a project gets RaySynapse, by language. The first language and the first way are chosen when the page opens.
// A new binding is one row here and its logo in the website. The C++ package is not in the central registries,
// so its commands bring the recipe of the release along. sdk.yml runs them as they stand here.
const clone = `git clone --depth 1 -b v${version} ${repo}`;
export const installs = [
  ['TypeScript', 'typescript', [
    ['npm', 'npm', ['npm install raysynapse'], 'TypeScript guide', 'docs/typescript/'],
  ]],
  ['C++', 'cplusplus', [
    ['vcpkg', 'vcpkg', [clone, 'vcpkg install raysynapse --overlay-ports=raysynapse/ports'], 'vcpkg guide', 'docs/distribution/#start-with-vcpkg'],
    ['Conan', 'conan', [clone, 'conan create raysynapse/packaging/conan -s compiler.cppstd=23 -c tools.cmake.cmaketoolchain:generator=Ninja --build=missing'], 'Conan guide', 'docs/distribution/#conan-2'],
  ]],
];
