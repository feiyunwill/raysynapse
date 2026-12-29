# The curve of the light probes, compiled for the CPU and compared with the sum over all directions.
find_program(SLANGC slangc REQUIRED NO_CMAKE_FIND_ROOT_PATH)
set(shape "${CMAKE_CURRENT_BINARY_DIR}/light-shape-cpu.hpp")
set(root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_custom_command(OUTPUT "${shape}"
    COMMAND "${SLANGC}" "${CMAKE_CURRENT_SOURCE_DIR}/shape.slang" -stage compute -entry shapeSample
        -I "${root}" -target cpp -O2 -o "${shape}"
    DEPENDS shape.slang "${root}/engine/device/shaders/light-shape.slang" VERBATIM)
add_executable(light-shape main.cpp "${shape}")
target_compile_features(light-shape PRIVATE cxx_std_23)
set_target_properties(light-shape PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_include_directories(light-shape PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME light-shape COMMAND light-shape)

# Compare contact and capture traversal in the real Slang source, without a GPU.
set(contact "${CMAKE_CURRENT_BINARY_DIR}/contact-cpu.hpp")
set(shaders "${root}/engine/device/shaders")
add_custom_command(OUTPUT "${contact}"
    COMMAND "${SLANGC}" "${CMAKE_CURRENT_SOURCE_DIR}/contact.slang" -stage compute -entry checkWalk
        -I "${shaders}" -target cpp -O2 -o "${contact}"
    DEPENDS contact.slang "${shaders}/diffuse-rays.slang" "${shaders}/diffuse-grid.slang" "${shaders}/light-shape.slang" VERBATIM)
add_executable(light-contact contact.cpp "${contact}")
target_compile_features(light-contact PRIVATE cxx_std_23)
set_target_properties(light-contact PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_include_directories(light-contact PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME light-contact COMMAND light-contact)
