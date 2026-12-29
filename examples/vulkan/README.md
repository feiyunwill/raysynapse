# A native Vulkan frame

This experimental [host](main.cpp) draws [Pocket Cosmos](../model-viewer/orrery.hpp) with the camera from the [first-frame check](../first-frame/planet.cpp). Look for a blue globe in a brass ring on a stand. The camera stays fixed and the program exits after 120 draws. It has no game controls.

## Desktop

From the checkout root, use a C++23 compiler, CMake 3.28 or newer, Ninja, a Vulkan SDK, a Vulkan 1.1 GPU and `slangc` on PATH. The window needs [SDL3](https://wiki.libsdl.org/SDL3/README-cmake) 3.2 or newer with Vulkan support. CMake can use an installed SDL3 package or a local source tree supplied with `-DVULKAN_SDL_ROOT=/path/to/SDL`. Only the host links SDL.

```sh
cmake -S examples/vulkan -B out/vulkan-frame -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/vulkan-frame --target vulkan-frame
out/vulkan-frame/vulkan-frame 120 out/vulkan-frame/frame.png
```

On Linux x86-64, run from a graphical session. Use `SDL_VIDEO_DRIVER=wayland` or `SDL_VIDEO_DRIVER=x11` before the executable to check a particular display server. On Windows, use a Visual Studio developer shell and add `.exe`. The two optional arguments are a draw count from 1 to 3600 and a final PNG path. Closing the window early skips the capture.

To test shader loading and drawing on a desktop GPU without a display server or SDL, run the same source offscreen. Invoke it by path so it can find its sibling `shaders` directory.

```sh
cmake -S examples/vulkan -B out/vk-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVULKAN_OFFSCREEN=ON
cmake --build out/vk-host --target vulkan-frame
out/vk-host/vulkan-frame 3 out/vk-proof/orrery.png
```

The default rejects a CPU-only Vulkan installation. For a diagnostic on a machine with a CPU implementation such as Mesa Lavapipe, pass `--software` first in the offscreen build. This explicitly selects a CPU adapter and fails if none is present. Use it to check startup and image output only. Display support and GPU performance need a separate hardware run.

```sh
out/vk-host/vulkan-frame --software 1 out/vk-proof/orrery-cpu.png
```

On Mesa 22.2.5 llvmpipe the renderer logs a warning and disables anisotropic filtering. This driver can fill transparent holes when gathering texture samples. The workaround requires Vulkan 1.2 or newer headers to read the driver version. Expect some differences in texture filtering and shadow edges compared with a GPU.

## Android

This is a debug APK recipe for arm64-v8a with API level 28 or higher and a Vulkan 1.1 GPU. Use a local [SDL 3.2.28 source tree](https://github.com/libsdl-org/SDL/tree/release-3.2.28/android-project), its matching Java activity, JDK 17, Android SDK 35, [NDK r28c](https://github.com/android/ndk/releases/tag/r28c) and platform tools. Put host CMake 3.28–3.31, Ninja and `slangc` on PATH and set `ANDROID_HOME` to the SDK.

In a POSIX shell at the checkout root, take a fresh copy of the [SDL Android project](https://wiki.libsdl.org/SDL3/README-android). Only the copy gets this example's [Gradle file](android.gradle).

```sh
export RAYSYNAPSE_ROOT="$PWD"
export SDL_ROOT=/absolute/path/to/SDL-release-3.2.28
export RS_CMAKE_VERSION="$(cmake --version | awk 'NR == 1 {print $3}')"
mkdir -p out
android_dir="$(mktemp -d "$PWD/out/vulkan-android.XXXXXX")"
cp -R "$SDL_ROOT/android-project/." "$android_dir/"
cp examples/vulkan/android.gradle "$android_dir/app/build.gradle"
cd "$android_dir"
sh gradlew :app:assembleDebug
unzip -l app/build/outputs/apk/debug/app-debug.apk | grep -E 'lib(SDL3|main).so|forward-(vs|ps).spv'
```

Check for both native libraries and both shaders. With one test phone connected and USB debugging enabled, run the following from the same directory.

```sh
sh gradlew :app:installDebug
adb shell am start -n org.raysynapse.frame/org.libsdl.app.SDLActivity
adb logcat -d | grep 'Vulkan adapter\|Vulkan frame failed'
```

CMake builds `libmain.so` and stages `forward-vs.spv` and `forward-ps.spv` under `assets/shaders` in the APK. At startup [SDL reads the assets](https://wiki.libsdl.org/SDL3/SDL_IOFromFile) and refreshes the regular files in the app's private `files/vulkan-frame` directory. No model download or shared storage is needed.

## Check the result

The log names the actual adapter. The window build also names the SDL video driver. [SDL supplies the instance extensions](https://wiki.libsdl.org/SDL3/SDL_Vulkan_GetInstanceExtensions) and [creates the surface](https://wiki.libsdl.org/SDL3/SDL_Vulkan_CreateSurface). The renderer calls the supplied destroy function before the host closes the window. The host updates the pixel dimensions on resize and drops the device on a background event so it can recreate it on return.

A PNG records the source image before presentation. Check the physical display separately, including resize, rotation and a trip to the home screen. Linux window systems, Android packaging, phone lifecycle and sustained performance still need real-device checks. This example exercises the [forward Device](../../engine/device/README.md).

If SDL cannot create a surface, verify the video driver and Vulkan window support. A GPU must support a graphics and compute queue and the window must accept an RGBA8 or BGRA8 blit. For a missing shader, rebuild the target and check the matching files beside the executable or inside the APK. If the driver loses the surface outside the normal pause sequence, relaunch the check.
