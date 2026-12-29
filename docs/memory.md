# See what fills the memory

List everything that the renderer keeps in graphics memory, by name and size, with the largest first. On Windows you also see how much the system lets your game have before frames slow down. A console command shows the list over the picture.

## Turn it on

**The list is off by default** because most players never need it. One line in the `Config` of the pipeline starts it, before the pipeline is made:

```cpp
config.trackMemory = true;
```

Then ask at any time:

```cpp
const auto memory = pipeline->memory();
std::puts(memory.text().c_str());
```

The first lines for [Physics Yard](../examples/physics-yard/README.md) at High look like this:

```text
Graphics memory 365.0 MB, at most 365.0 MB
Program memory 78.3 MB
88.6 MB  Scene draws (3)
70.3 MB  Temporal history (4)
64.0 MB  Sun map (2)
```

A number in brackets counts pieces that share a name, kind and heap. Each row of `uses` keeps its peak until the last such piece leaves. The total peak survives. Save `memory.json()` at intervals if you want to compare earlier levels.

### Separate graphics and process memory

Take a sample after loading, at the same camera on each visit and after the last in-flight frame has retired. The JSON gives byte counts. An unavailable optional counter reads `null`. These views overlap.

| What you want to know | Where to look |
|---|---|
| How much the renderer owns | `bytes` is the sum of the live rows. On Direct3D 12 each row names its heap. A device allocation need not be resident. |
| How much is moving between devices | `transfers.upload` and `transfers.readback` count allocated buffers, including idle space. Both are in `bytes`. Their peaks can happen in different frames. |
| What the adapter charges this process | Compare `used` with `budget` for the local segment and `nonLocalUsed` with `nonLocalBudget` for the other segment. |
| How much Windows has committed | `program` is private commit. Compare with `peakCommit`. `sharedCommit` is a separate counter. |
| What is in RAM | `workingSet` includes shared pages. `privateWorkingSet` is the private part. Compare the whole with `peakWorkingSet`. |
| What one heap holds | Compare `heapAllocated`, `heapCommitted` and `heapReserved` for the default Windows process heap only. A gap can include overhead and reusable space. |
| Whether creation failed | `failedResourceAllocations` counts failed committed-resource calls through the Direct3D context, even when a fallback succeeded. |

On Vulkan, look for `Vulkan device-mapped vertices` and `Vulkan device-mapped indices`. The renderer prefers coherent, CPU-visible device memory for these inputs and skin data. A small or missing heap can put them in host memory instead. Check frame time on the actual device. The tracked total includes mapped buffers. It cannot tell you physical VRAM use or the working set. Read process peaks from the OS when these counters are absent.

### Show it in the game

With a [console](console.md), one line adds the commands `memory`, `graphics`, `lose-device`, `layer` and `profiler`:

```cpp
#include <engine/device/console-commands.hpp>

engine::gpu::addCommands(console, {.pipeline = [&]() -> engine::gpu::Pipeline& { return *pipeline; },
                                   .layer = &layer, .profiler = &profiler});
```

Leave `layer` or `profiler` out when your game has none.

### Stay inside the budget

Windows gives each program a budget that changes while others run. Look at it once a second:

```cpp
if (memory.used && memory.budget && *memory.used > *memory.budget)
    lowerTheQuality();
```

### Find a leak

Note `bytes` when a level has started, leave it, start it again and compare. A name that grows each time is the one.

### Check a scene upload

Use `pipeline->textureStats().sourceBytes` for the size of the original mip chains, including [textures left on disk](loading.md#leave-large-textures-in-the-pack). `gpuBytes` counts the uploaded image data before device padding. Compare `memory.program` after loading with the same scene loaded normally. A texture's `byteCount()` stays the same when its `bytes` vector is empty and a source supplies the pixels.

## Cost

Each buffer and image that is made or freed takes about a microsecond more. A frame that makes none costs nothing. `memory()` sorts a list of about 40 names, so ask once a second and not in every frame.

Direct3D 12 uploads large scene buffers in pieces of at most 96 MiB. Each extra piece waits for the previous copy during setup. [How the upload works](engineering/how-it-works.md#loading).

## Limits

- **A browser does not tell its memory.** The sizes are worked out from what the renderer asked for. The browser and the driver need some more.
- **In a browser, your own images and buffers that nobody uses leave late**, when the page collects its garbage. What a pipeline made leaves at once when you close the pipeline.
- **`Program memory` in a browser never shrinks.** WebAssembly keeps what it has taken.
- **Only the renderer is in the list.** On Windows, `used` counts all of the program, with what your own Direct3D code made.
- **A temporary buffer can leave before the first frame.** The overall graphics peak includes it. The list shows only names still in use. On Windows `program` is the current private memory of the process. Sample during loading to see its peak.
- **The window's own images are missing.** They belong to the system.
- **Do not add rows from different views.** A transfer can appear in both process and adapter accounts. Third-party allocators, private heaps, driver internals and virtual reservations need separate tools. A gap between private commit and the working set cannot identify an owner.

## When it fails

- **`Graphics memory is not tracked`.** `trackMemory` was off when the pipeline was made.
- **`used` and `budget` are empty.** You are in a browser, or the driver does not tell. `json()` says `null`.
- **`Without a name`.** Something made on the same device by your page. Give it a `label`.
- **A name is far too large.** Look for its option in the guide of the feature. Shadows, the history of the picture and the size of the window take most.
