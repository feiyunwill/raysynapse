# Glossary

| Term | Meaning in a game |
|---|---|
| Tier | A bundle of quality settings. Low, Medium and High are the three starter tiers. |
| Preset | The host's selected tier, represented by `host::Preset`. Auto chooses one for the device. |
| Pass | One stage of rendering work, such as drawing depth from a light. |
| Page | A square region of the shadow atlas reserved for a light view. |
| Cascade | A section of a camera's depth range covered by its own directional shadow projection. |
| History | Data kept from earlier frames for a particular view. Reset it on a camera cut. |
| Upscaling | Drawing a smaller scene and rebuilding it at the output size. Menus can keep their full resolution. See [upscaling](upscaling.md). |
| Upscaling mode | The requested scene size and detail tradeoff. Native keeps full size; Off restores the game's saved filter. |
| Upscaling technique | The algorithm that rebuilds the scene. The active technique can differ from the request when support or memory is missing. |
| DLSS | NVIDIA's optional reconstruction program for supported Windows hardware. The game supplies its signed runtime files. |
| FSR | AMD's family of image reconstruction techniques. Built-in FSR rebuilds detail using the current picture and earlier frames. |
| Spatial enlargement | Making the current picture larger without using earlier frames. It saves history memory but cannot reuse earlier detail. |
| Packet | The draw data prepared for a frame. Keep the referenced resources alive until the GPU finishes. |
| Stage | The scene owner that manages instances, poses and edits. Synchronise it before drawing. |
| Pipeline | The device object that turns a scene and a camera into pixels and owns resources for the chosen features. |
| Profile | A prepared choice of sample count and sun-map resolution. Selecting it leaves your other tier decisions to the host. |

See [a frame in order](game-api.md#what-happens-every-frame) and [change a feature](choose.md).
