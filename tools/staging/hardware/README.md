# Check an indexed draw without a renderer

The [offscreen example](indexed.cpp) exercises the private [render hardware interface](../../../engine/device/rhi/device.hpp). It uses the same C++ code for D3D12, Vulkan and Chromium WebGPU. It doesn't load a scene, call the public renderer, create a window or present a frame. For applications, use the [public device target](../../../engine/device/README.md).

## Run the CPU checks

Use a C++23 compiler, Ninja and CMake 3.28 or newer in a source checkout. The root build needs GLM. The contract tests themselves use only the standard library. Run from the repository root.

```sh
cmake -G Ninja -S . -B out/contracts -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build out/contracts --target engine-rhi-storage-tests engine-rhi-recording-tests engine-rhi-address-tests engine-render-graph-tests
ctest --test-dir out/contracts -R "engine-(rhi|render-graph)-" --output-on-failure
```

[Storage](../../../engine/device/tests/rhi/storage-tests.cpp) exercises replacement, foreign references, pinned views and delayed completion. [Recording](../../../engine/device/tests/rhi/recording-tests.cpp) links a spy adapter into the same device code. Invalid arguments leave the reference budget available for a corrected command. A native recording error discards the encoder. A failure during submission holds the resources until the queue is drained or destroyed. [Addresses](../../../engine/device/tests/rhi/address-tests.cpp) releases a buffer whose address was recorded and reads its memory when the queue runs.

The [graph tests](../../../engine/device/tests/graph/tests.cpp) inspect the actual dependency edges, versions and physical ranges. A bad batch must produce zero calls to the spy encoder. The [odd-size workload](../../../engine/device/tests/graph/focus.cpp) compares a graph and an explicit schedule using logical allocation sizes. Its separate scene and output images are test inputs. GPU heap alignment and residency need hardware measurements.

## Run the three-API comparison

The contributor check below targets a Windows RTX 4090, a Visual Studio x64 developer shell, Ninja, Slang and Vulkan SDK 1.1 or later. Set up Emscripten with the emdawnwebgpu port and use Node 24 for the comparison tools. Set `PLAYWRIGHT_PATH` to an installed Playwright package directory with Chromium available. Neither the browser nor the Node comparison tools are linked into the native builds.

```sh
cmake -G Ninja -S tools/staging/hardware -B out/tri-dx -DCMAKE_BUILD_TYPE=Release
cmake -G Ninja -S tools/staging/hardware -B out/tri-vk -DCMAKE_BUILD_TYPE=Release -DENGINE_VULKAN=ON
emcmake cmake -G Ninja -S tools/staging/hardware -B out/tri-web -DCMAKE_BUILD_TYPE=Release
cmake --build out/tri-dx
cmake --build out/tri-vk
cmake --build out/tri-web
node tools/staging/hardware/check-native.mjs --out out/tri-native-result out/tri-dx out/tri-vk
node tools/staging/hardware/check-web.mjs --build out/tri-web --native out/tri-native-result --out out/tri-web-result
```

Repeat with `-DRHI_TEST_FAILURES=ON` on all three configure commands, separate build and output directories, and `--faults` on both Node commands. The programs inject partial construction and signal failures. WebGPU also submits an upload before simulating failure. A new device must complete the original workload. These controls do not reset the driver.

The native harness copies each executable and shader pair into a fresh directory. It records file digests, hardware identity and four tight, top-to-bottom RGBA8 images. The first draw uses a 127 × 73 target and indices 1, 2 and 3. A clear-only frame, a 64 × 64 draw and an exact repeat follow. Both the readback buffer and destination start with sentinel values. The checks cover alpha, orientation, interpolation, row padding, index offsets and identical output across APIs. A subpixel tolerance applies only to the analytic color check. The cross-API byte comparison has no tolerance.

Chromium must identify the same hardware before loading the module. A missing or masked adapter, device loss, validation error, timeout, unrecognized program pair or missing frame fails the check. The browser host checks error scopes as well as asynchronous mapping and queue completion. Inspect `stdout.log`, `stderr.log`, `report.json` and the raw captures where available. Keep the failed directory and use a new name for each retry. Run `node --test tools/hardware.test.mjs` to exercise the verifier without a GPU.
