cmake_minimum_required(VERSION 3.28)
project(VulkanFrame LANGUAGES C CXX)

option(VULKAN_OFFSCREEN "Desktop smoke test without a window or SDL" OFF)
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
engine_stage_forward(${player})
if(ANDROID)
    # Only the two programs used by this example enter the APK.
    add_custom_command(TARGET main POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${VULKAN_ANDROID_ASSETS}/shaders"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE_DIR:main>/shaders/forward-vs.spv" "$<TARGET_FILE_DIR:main>/shaders/forward-ps.spv"
            "${VULKAN_ANDROID_ASSETS}/shaders" VERBATIM)
endif()
