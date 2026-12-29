cmake_minimum_required(VERSION 3.28)
project(VulkanFrame LANGUAGES C CXX)

option(VULKAN_OFFSCREEN "Desktop smoke test without a window or SDL" OFF)
option(VULKAN_PHYSICAL "Use the model viewer camera and photometric raster pipeline" OFF)
set(VULKAN_SDL_ROOT "" CACHE PATH "Optional SDL3 source directory instead of an installed SDL3 package")
set(VULKAN_ANDROID_ASSETS "" CACHE PATH "Generated assets directory read by the Android app")
set(ENGINE_EXPERIMENTAL_VULKAN ON)
set(BUILD_TESTING OFF)
add_subdirectory("../../engine" renderer)

if(ANDROID)
    if(VULKAN_OFFSCREEN OR NOT VULKAN_ANDROID_ASSETS)
        message(FATAL_ERROR "Use the SDL3 Android host and set VULKAN_ANDROID_ASSETS as in examples/vulkan/README.md")
    endif()
    # SDLActivity loads libSDL3.so and calls the entry point in libmain.so.
    set(player main)
    add_library(main SHARED main.cpp)
else()
    set(player vulkan-frame)
    add_executable(vulkan-frame main.cpp)
endif()

if(VULKAN_OFFSCREEN)
    target_compile_definitions(${player} PRIVATE VULKAN_OFFSCREEN=1)
else()
    if(VULKAN_SDL_ROOT)
        set(SDL_SHARED ON)
        set(SDL_STATIC OFF)
        add_subdirectory("${VULKAN_SDL_ROOT}" sdl EXCLUDE_FROM_ALL)
    else()
        find_package(SDL3 3.2 CONFIG REQUIRED)
    endif()
    target_link_libraries(${player} PRIVATE SDL3::SDL3)
    if(WIN32 AND TARGET SDL3::SDL3-shared)
        add_custom_command(TARGET ${player} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:SDL3::SDL3-shared>" "$<TARGET_FILE_DIR:${player}>"
            VERBATIM)
    endif()
endif()

target_link_libraries(${player} PRIVATE engine::device)
if(VULKAN_PHYSICAL)
    target_compile_definitions(${player} PRIVATE VULKAN_PHYSICAL=1)
    engine_stage_pipeline(${player})
    engine_stage_shaders(${player} engine-photometric-shaders)
    set(programs light-vs physical-light-ps scene-vs physical-scene-ps resolve-vs physical-resolve-ps)
else()
    engine_stage_forward(${player})
    set(programs forward-vs forward-ps)
endif()
if(ANDROID)
    # Keep one list for the APK and the host's private shader directory.
    set(names)
    set(files)
    foreach(program IN LISTS programs)
        string(APPEND names "\"${program}.spv\",")
        list(APPEND files "$<TARGET_FILE_DIR:main>/shaders/${program}.spv")
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader-list.hpp"
        CONTENT "inline constexpr const char* stagedShaders[] = {${names}};\n")
    target_include_directories(main PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    add_custom_command(TARGET main POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${VULKAN_ANDROID_ASSETS}/shaders"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            ${files}
            "${VULKAN_ANDROID_ASSETS}/shaders" VERBATIM)
endif()
