# Windows generators can emit batch files. cmd.exe limits each line to 8191
# characters, including the destination and the generator's error handling.
# Count quoted source paths and reserve room for those additions.
function(_engine_copy_commands out folder)
    set(commands "")
    set(part "")
    set(used 0)
    foreach(file IN LISTS ARGN)
        string(LENGTH "${file}" size)
        math(EXPR next "${used} + ${size} + 3")
        list(LENGTH part count)
        if(count EQUAL 100 OR (count AND next GREATER 6000))
            list(APPEND commands COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${part} "${folder}")
            set(part "")
            math(EXPR next "${size} + 3")
        endif()
        list(APPEND part "${file}")
        set(used "${next}")
    endforeach()
    if(part)
        list(APPEND commands COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${part} "${folder}")
    endif()
    set(${out} "${commands}" PARENT_SCOPE)
endfunction()

# Stage the stock profile only for consumers that use it. A specialized host
# can link the same device primitives without shipping these two shaders.
# Stage the programs of the custom target `shaders` with `target`. Native builds copy them into
# shaders/ beside the player. A browser build copies them into one engine-owned folder,
# <build>/<target>-shaders, preloaded as /shaders. That folder is emptied when the target links,
# so a program the host stops staging, or stages under a new name, is not preloaded. Keep no
# files of your own there.
if(NOT COMMAND _engine_is_vulkan)
    include("${CMAKE_CURRENT_LIST_DIR}/compile.cmake")
endif()
function(engine_stage_shaders target shaders)
    if(TARGET RaySynapse::${shaders})
        set(shaders RaySynapse::${shaders})
    endif()
    get_target_property(files ${shaders} FILES)
    add_dependencies(${target} ${shaders})
    if(ARGC GREATER 2)
        if(NOT ARGC EQUAL 3 OR NOT ARGV2 STREQUAL "DIRECTIONAL_REFINEMENT")
            message(FATAL_ERROR "Expected optional DIRECTIONAL_REFINEMENT")
        endif()
        get_target_property(extra ${shaders}-refinement FILES)
        add_dependencies(${target} ${shaders}-refinement)
        list(APPEND files ${extra})
    endif()
    get_property(kinds GLOBAL PROPERTY _ENGINE_CAMERA_KINDS)
    foreach(file IN LISTS files)
        foreach(kind IN LISTS kinds)
            get_property(recipe GLOBAL PROPERTY "ENGINE_${kind}_${file}")
            get_property(prebuilt GLOBAL PROPERTY "ENGINE_${kind}_PREBUILT_${file}")
            if(recipe OR prebuilt)
                set_property(TARGET ${target} APPEND PROPERTY ENGINE_${kind}_CAMERAS "${file}")
            endif()
        endforeach()
    endforeach()
    _engine_is_vulkan(_vulkan)
    if(_vulkan)
        # One source path per line, in copy order. Keep the final property lookup
        # at generation time so deferred camera variants join the same list.
        set_property(TARGET ${target} APPEND PROPERTY ENGINE_STAGED_SHADER_FILES ${files})
        get_target_property(manifest ${target} ENGINE_SHADER_MANIFEST)
        if(NOT manifest)
            set(manifest "${CMAKE_CURRENT_BINARY_DIR}/${target}-shaders-$<CONFIG>.txt")
            set_property(TARGET ${target} PROPERTY ENGINE_SHADER_MANIFEST "${manifest}")
            file(GENERATE OUTPUT "${manifest}"
                CONTENT "$<JOIN:$<TARGET_PROPERTY:${target},ENGINE_STAGED_SHADER_FILES>,\n>\n"
                NEWLINE_STYLE LF)
        endif()
    endif()
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${files})
    if(EMSCRIPTEN)
        set_property(TARGET ${target} PROPERTY CXX_SCAN_FOR_MODULES OFF)
        # Copy into one folder and preload it once. A preload per file outgrew the Windows
        # command line once a host staged about fifty programs.
        get_target_property(folder ${target} ENGINE_SHADER_FOLDER)
        if(NOT folder)
            set(folder "${CMAKE_CURRENT_BINARY_DIR}/${target}-shaders")
            set_property(TARGET ${target} PROPERTY ENGINE_SHADER_FOLDER "${folder}")
            file(MAKE_DIRECTORY "${folder}")
            target_link_options(${target} PRIVATE "SHELL:--preload-file \"${folder}@/shaders\"")
            # Empty it before the copies below, so a program the host stops staging is neither
            # preloaded nor found by name.
            add_custom_command(TARGET ${target} PRE_LINK
                COMMAND "${CMAKE_COMMAND}" -E remove_directory "${folder}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${folder}"
                VERBATIM)
        endif()
        _engine_copy_commands(copies "${folder}" ${files})
        add_custom_command(TARGET ${target} PRE_LINK ${copies} VERBATIM)
    else()
        _engine_copy_commands(copies "$<TARGET_FILE_DIR:${target}>/shaders" ${files})
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/shaders" ${copies}
            VERBATIM)
    endif()
    get_property(traced TARGET ${target} PROPERTY ENGINE_RAY_GROUPS SET)
    if(traced)
        _engine_stage_ray_cameras(${target})
    endif()
endfunction()

# Second programs for the cameras staged on this target since the last call, grid and baked ones too. They read rays.
function(_engine_stage_ray_cameras target)
    get_target_property(cameras ${target} ENGINE_RAYS_CAMERAS)
    get_target_property(made ${target} ENGINE_RAYS_MADE)
    if(made)
        list(REMOVE_ITEM cameras ${made})
    endif()
    if(NOT cameras)
        return()
    endif()
    list(REMOVE_DUPLICATES cameras)
    set_property(TARGET ${target} APPEND PROPERTY ENGINE_RAYS_MADE ${cameras})
    get_target_property(count ${target} ENGINE_RAY_GROUPS)
    math(EXPR count "${count} + 1")
    set_property(TARGET ${target} PROPERTY ENGINE_RAY_GROUPS ${count})
    _engine_camera_variants(RAYS ${target}-ray-cameras-${count} ${cameras})
    engine_stage_shaders(${target} ${target}-ray-cameras-${count})
endfunction()

function(engine_stage_indirect_light target)
    engine_stage_shaders(${target} engine-indirect-shaders)
endfunction()

# Forward hosts get the HUD with the stock profile. Pipeline hosts that call
# Pipeline::setHud opt in here. Staging twice on one target is harmless.
function(engine_stage_hud target)
    get_target_property(staged ${target} ENGINE_STAGED_HUD)
    if(staged)
        return()
    endif()
    set_property(TARGET ${target} PROPERTY ENGINE_STAGED_HUD TRUE)
    engine_stage_shaders(${target} engine-hud-shaders)
endfunction()

function(engine_stage_forward target)
    engine_stage_shaders(${target} engine-forward-shaders)
    engine_stage_hud(${target})
    if(WIN32 AND TARGET engine-upscale AND COMMAND engine_stage_upscale_notices)
        engine_stage_upscale_notices(${target})
    endif()
endfunction()

function(engine_stage_pipeline target)
    engine_stage_shaders(${target} engine-pipeline-shaders)
    if(WIN32 AND TARGET engine-upscale AND COMMAND engine_stage_upscale_notices)
        engine_stage_upscale_notices(${target})
    endif()
endfunction()

# Quality::upscale. In a browser the optional implementation fetches this separate
# group only when the option is present. It is never part of the ordinary .data.
# Its complete MIT notice travels with compiled programs, whose comments are gone.
# Call after camera/material, grid and baked groups so their optional biased
# camera recipes join this group, without replacing the ordinary staged files.
function(engine_stage_upscaling target)
    get_target_property(staged ${target} ENGINE_STAGED_UPSCALING)
    if(staged)
        return()
    endif()
    set_property(TARGET ${target} PROPERTY ENGINE_STAGED_UPSCALING TRUE)
    cmake_language(EVAL CODE "cmake_language(DEFER CALL _engine_upscale_later [[${target}]])")
endfunction()
function(_engine_upscale_later target)
    cmake_language(EVAL CODE "cmake_language(DEFER CALL _engine_upscale_last [[${target}]])")
endfunction()
function(_engine_upscale_last target)
    cmake_language(EVAL CODE "cmake_language(DEFER CALL _engine_upscale_programs [[${target}]])")
endfunction()
# A browser copies all programs into one folder, where the last copy of a name wins.
function(_engine_last_named list)
    if(NOT EMSCRIPTEN)
        return()
    endif()
    set(files ${${list}})
    list(REVERSE files)
    set(names)
    set(chosen)
    foreach(file IN LISTS files)
        cmake_path(GET file FILENAME name)
        if(NOT name IN_LIST names)
            list(APPEND names "${name}")
            list(APPEND chosen "${file}")
        endif()
    endforeach()
    list(REVERSE chosen)
    set(${list} ${chosen} PARENT_SCOPE)
endfunction()
# Air camera recipes arrive after other deferred material variants.
function(_engine_upscale_programs target)
    set(group engine-upscaling-shaders)
    if(TARGET RaySynapse::${group})
        set(group RaySynapse::${group})
    endif()
    get_target_property(files ${group} FILES)
    set(cameraGroup)
    set(blendGroup)
    get_target_property(cameras ${target} ENGINE_UPSCALE_CAMERAS)
    if(cameras)
        _engine_last_named(cameras)
        set(cameraGroup ${target}-upscaling-cameras)
        _engine_camera_variants(UPSCALE ${cameraGroup} ${cameras})
        get_target_property(cameraFiles ${cameraGroup} FILES)
        list(APPEND files ${cameraFiles})
    endif()
    get_target_property(blended ${target} ENGINE_UPSCALE_BLEND_CAMERAS)
    if(blended)
        _engine_last_named(blended)
        set(blendGroup ${target}-upscaling-blend-cameras)
        _engine_camera_variants(UPSCALE_BLEND ${blendGroup} ${blended})
        get_target_property(blendFiles ${blendGroup} FILES)
        list(APPEND files ${blendFiles})
        add_dependencies(${cameraGroup} ${blendGroup})
    endif()
    get_target_property(hasAtmosphere ${target} ENGINE_HAS_ATMOSPHERE)
    set(atmoGroup)
    if(hasAtmosphere)
        set(atmoGroup engine-upscaling-atmosphere-shaders)
        if(TARGET RaySynapse::${atmoGroup})
            set(atmoGroup RaySynapse::${atmoGroup})
        endif()
        get_target_property(atmoFiles ${atmoGroup} FILES)
        list(APPEND files ${atmoFiles})
    endif()
    get_target_property(notice ${group} ENGINE_NOTICE)
    if(NOT notice)
        set(notice "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/upscaling/NOTICE.txt")
    endif()
    if(EMSCRIPTEN)
        find_program(ENGINE_NODE node REQUIRED NO_CMAKE_FIND_ROOT_PATH)
        set(packer "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/pack-upscaling.mjs")
        set(folder "${CMAKE_CURRENT_BINARY_DIR}/${target}-upscaling")
        list(JOIN files "\n" list)
        file(GENERATE OUTPUT "${folder}/programs.txt" CONTENT "${list}\n")
        add_custom_command(OUTPUT "${folder}/shaders.json"
            COMMAND "${ENGINE_NODE}" "${packer}" "${folder}/programs.txt" "${notice}" "${folder}/shaders.json"
            DEPENDS ${files} "${folder}/programs.txt" "${notice}" "${packer}" VERBATIM)
        add_custom_target(${target}-upscaling-group DEPENDS "${folder}/shaders.json")
        add_dependencies(${target}-upscaling-group ${group})
        if(cameraGroup)
            add_dependencies(${target}-upscaling-group ${cameraGroup})
        endif()
        if(atmoGroup)
            add_dependencies(${target}-upscaling-group ${atmoGroup})
        endif()
        add_dependencies(${target} ${target}-upscaling-group)
        target_link_options(${target} PRIVATE "SHELL:-Wl,--undefined=raysynapse_upscaling")
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${folder}/shaders.json" "${notice}")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/upscaling"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${folder}/shaders.json" "$<TARGET_FILE_DIR:${target}>/upscaling/shaders.json"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${notice}" "$<TARGET_FILE_DIR:${target}>/upscaling/NOTICE.txt"
            VERBATIM)
    else()
        engine_stage_shaders(${target} ${group})
        if(cameraGroup)
            engine_stage_shaders(${target} ${cameraGroup})
        endif()
        if(blendGroup)
            engine_stage_shaders(${target} ${blendGroup})
        endif()
        if(atmoGroup)
            engine_stage_shaders(${target} ${atmoGroup})
        endif()
        if(TARGET engine-upscale AND COMMAND engine_stage_upscale_notices)
            engine_stage_upscale_notices(${target})
        endif()
        if(MSVC)
            target_link_options(${target} PRIVATE "/INCLUDE:raysynapse_upscaling")
        else()
            target_link_options(${target} PRIVATE "-Wl,--undefined=raysynapse_upscaling")
        endif()
    endif()
    _engine_is_vulkan(_vulkan)
    if(_vulkan)
        # Android packages the generated manifest, independently of TARGET_FILE_DIR.
        set_property(TARGET ${target} APPEND PROPERTY ENGINE_STAGED_SHADER_FILES "${notice}")
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${notice}")
    endif()
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/licenses"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${notice}" "$<TARGET_FILE_DIR:${target}>/licenses/FSR3.txt"
        VERBATIM)
endfunction()

function(engine_stage_atmosphere target)
    engine_stage_shaders(${target} engine-atmosphere-shaders ${ARGN})
    set_target_properties(${target} PROPERTIES ENGINE_HAS_ATMOSPHERE TRUE)
    _engine_stage_output_atmosphere(${target})
endfunction()

function(engine_stage_photometric target)
    engine_stage_shaders(${target} engine-photometric-shaders ${ARGN})
    engine_stage_virtual_geometry(${target})
    engine_stage_occlusion_culling(${target})
endfunction()

# Stock SDK cameras are precompiled. Source builds and application materials
# use the original camera's Slang flags and include dependencies. KIND also covers UPSCALE cameras.
function(_engine_camera_variants kind group)
    get_property(profile GLOBAL PROPERTY "_ENGINE_CAMERA_PROFILE_${kind}")
    if(NOT profile)
        message(FATAL_ERROR "Unknown camera variant family '${kind}'")
    endif()
    list(POP_FRONT profile prefix)
    set(cameras ${ARGN})
    set(stock FALSE)
    if("${ARGV2}" STREQUAL "STOCK")
        list(POP_FRONT cameras)
        set(stock TRUE)
    endif()
    list(REMOVE_DUPLICATES cameras)
    if(kind MATCHES "^UPSCALE")
        _engine_last_named(cameras)
    endif()
    set(programs)
    foreach(file IN LISTS cameras)
        get_property(variant GLOBAL PROPERTY "ENGINE_${kind}_PREBUILT_${file}")
        if(variant)
            foreach(program IN LISTS variant)
                if(NOT EXISTS "${program}")
                    message(FATAL_ERROR "Missing installed ${kind} shader '${program}'. Reinstall the matching device package.")
                endif()
            endforeach()
        else()
            get_property(recipe GLOBAL PROPERTY "ENGINE_${kind}_${file}")
            if(NOT recipe)
                message(FATAL_ERROR "No ${kind} camera recipe for '${file}'. Check shader staging order and options.")
            endif()
            get_property(ENGINE_SHADER_DEPENDS GLOBAL PROPERTY "ENGINE_${kind}_DEPS_${file}")
            list(POP_FRONT recipe name)
            if(kind MATCHES "^UPSCALE" AND EMSCRIPTEN)
                cmake_path(GET name FILENAME name)
            endif()
            engine_shader(variant "${CMAKE_CURRENT_BINARY_DIR}/${group}" ${prefix}${name} ${recipe} ${profile})
        endif()
        if(stock)
            _engine_record_variant("${kind}" "${file}" ${variant})
        endif()
        list(APPEND programs "${variant}")
    endforeach()
    add_custom_target(${group} DEPENDS ${programs})
    set_property(TARGET ${group} PROPERTY FILES "${programs}")
endfunction()

# Call after staging photometric lighting, optional camera passes and materials.
function(engine_stage_diffuse_grid target)
    get_target_property(cameras ${target} ENGINE_GRID_CAMERAS)
    if(NOT cameras)
        message(FATAL_ERROR "Stage photometric lighting and materials before engine_stage_diffuse_grid(${target})")
    endif()
    _engine_camera_variants(GRID ${target}-grid-cameras ${cameras})
    engine_stage_shaders(${target} engine-grid-shaders)
    engine_stage_shaders(${target} ${target}-grid-cameras)
endfunction()

# Quality::bakedLight. Call after staging photometric lighting, optional camera passes and
# materials. It builds one more variant of each camera program staged so far.
function(engine_stage_baked_light target)
    get_target_property(cameras ${target} ENGINE_BAKED_CAMERAS)
    if(NOT cameras)
        message(FATAL_ERROR "Stage photometric lighting and materials before engine_stage_baked_light(${target})")
    endif()
    _engine_camera_variants(BAKED ${target}-baked-cameras ${cameras})
    engine_stage_shaders(${target} ${target}-baked-cameras)
endfunction()

# Stage the four atmosphere linear resolves once both output and atmosphere are staged, in either order.
function(_engine_stage_output_atmosphere target)
    get_target_property(hasOutput ${target} ENGINE_STAGED_OUTPUT)
    get_target_property(hasAtmosphere ${target} ENGINE_HAS_ATMOSPHERE)
    get_target_property(staged ${target} ENGINE_STAGED_OUTPUT_ATMOSPHERE)
    if(hasOutput AND hasAtmosphere AND NOT staged)
        set_property(TARGET ${target} PROPERTY ENGINE_STAGED_OUTPUT_ATMOSPHERE TRUE)
        if(TARGET engine-output-atmosphere-shaders OR TARGET RaySynapse::engine-output-atmosphere-shaders)
            engine_stage_shaders(${target} engine-output-atmosphere-shaders)
        endif()
    endif()
endfunction()

# Automatic exposure and HDR output. Pair with Quality::outputPass.
# Atmosphere linear resolves are staged only when the target also calls engine_stage_atmosphere.
function(engine_stage_output target)
    get_target_property(staged ${target} ENGINE_STAGED_OUTPUT)
    if(NOT staged)
        set_property(TARGET ${target} PROPERTY ENGINE_STAGED_OUTPUT TRUE)
        if(TARGET engine-output-physical-shaders OR TARGET RaySynapse::engine-output-physical-shaders)
            engine_stage_shaders(${target} engine-output-physical-shaders)
        else()
            engine_stage_shaders(${target} engine-output-shaders)
        endif()
    endif()
    _engine_stage_output_atmosphere(${target})
endfunction()

# Programs with a folder of their own. A browser build preloads it with one short link option. Installed
# programs share one directory, so there only the selected files go through the normal helper.
function(_engine_stage_folder target programs)
    if(EMSCRIPTEN AND NOT TARGET RaySynapse::${programs})
        get_target_property(files ${programs} FILES)
        get_target_property(folder ${programs} ENGINE_FOLDER)
        add_dependencies(${target} ${programs})
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${files})
        set_property(TARGET ${target} PROPERTY CXX_SCAN_FOR_MODULES OFF)
        target_link_options(${target} PRIVATE "SHELL:--preload-file \"${folder}@/shaders\"")
    else()
        engine_stage_shaders(${target} ${programs})
    endif()
endfunction()

# Volumetric fog. Pair with Quality::fogTile and the photometric programs. See docs/fog.md.
function(engine_stage_fog target)
    _engine_stage_in_air(${target} engine-fog-shaders)
endfunction()

# Live fire and smoke. Pair with Quality::volumes and the photometric programs. See docs/volumes.md.
function(engine_stage_volumes target)
    _engine_stage_in_air(${target} engine-volume-shaders)
endfunction()

# A panorama as the sky behind the scene. Pair with Quality::sky. See docs/sky.md.
function(engine_stage_sky target)
    engine_stage_shaders(${target} engine-sky-shaders)
endfunction()

# A sky from sun and air. Pair with Quality::openSky and the photometric programs. See docs/open-sky.md.
function(engine_stage_open_sky target)
    _engine_stage_air(${target} SKY engine-open-sky-shaders)
endfunction()

# Rain, snow, wet and snowy ground. Pair with Quality::weather, Quality::outputPass and the photometric programs. See
# docs/rain-and-snow.md. Like the open sky it builds one more variant of each camera program that the target stages, and of
# those for fog, fire, smoke and bounced light, before or after it. In the browser one variant serves both.
function(engine_stage_weather target)
    _engine_stage_air(${target} WEATHER engine-weather-shaders)
endfunction()

# KIND is SKY or WEATHER. Staging twice on one target is harmless.
function(_engine_stage_air target kind programs)
    get_target_property(staged ${target} ENGINE_STAGED_${kind})
    if(staged)
        return()
    endif()
    set_property(TARGET ${target} PROPERTY ENGINE_STAGED_${kind} TRUE)
    _engine_stage_folder(${target} ${programs})
    _engine_air_later(${target})
    if(EMSCRIPTEN) # Their C++ stays out of a download that never needs it. See webgpu/parts.hpp.
        string(TOLOWER "raysynapse_${kind}" code)
        target_link_options(${target} PRIVATE "SHELL:-Wl,--undefined=${code}")
    endif()
endfunction()
# Programs that the open sky and weather have variants of, beside the cameras.
function(_engine_stage_in_air target programs)
    set_property(TARGET ${target} APPEND PROPERTY ENGINE_IN_AIR ${programs})
    _engine_air_later(${target})
endfunction()
function(_engine_air_later target)
    get_target_property(waits ${target} ENGINE_AIR_LATER)
    if(NOT waits)
        set_property(TARGET ${target} PROPERTY ENGINE_AIR_LATER TRUE)
        cmake_language(EVAL CODE "cmake_language(DEFER CALL _engine_air_last [[${target}]])")
    endif()
endfunction()
# A game may stage its light that bounces at the end of its file as well, after this. Waiting once more puts the sky behind it.
function(_engine_air_last target)
    cmake_language(EVAL CODE "cmake_language(DEFER CALL _engine_air_programs [[${target}]])")
endfunction()
# Runs when the target has staged everything. A game without a sky and without weather gets the plain programs alone.
# Windows gets variants with a name of their own beside them, and the Pipeline picks. In the browser a variant takes the
# place of the plain program, so that no player downloads both.
function(_engine_air_programs target)
    set(kinds "")
    foreach(kind IN ITEMS SKY WEATHER)
        get_target_property(staged ${target} ENGINE_STAGED_${kind})
        if(staged)
            list(APPEND kinds ${kind})
        endif()
    endforeach()
    get_target_property(groups ${target} ENGINE_IN_AIR)
    if(groups)
        list(REMOVE_DUPLICATES groups)
        foreach(group IN LISTS groups)
            if(kinds)
                engine_stage_shaders(${target} ${group})
            else()
                _engine_stage_folder(${target} ${group})
            endif()
        endforeach()
    endif()
    if(EMSCRIPTEN AND kinds)
        set(kinds WEATHER)
    endif()
    foreach(kind IN LISTS kinds)
        get_target_property(programs ${target} ENGINE_${kind}_CAMERAS)
        set(cameras ${programs})
        list(FILTER cameras EXCLUDE REGEX "/(fog|volume|diffuse|ambient-occlusion)-[^/]*$")
        if(NOT cameras)
            message(FATAL_ERROR "engine_stage_open_sky(${target}) and engine_stage_weather(${target}) need photometric "
                                "lighting. Stage engine_stage_photometric(${target})")
        endif()
        string(TOLOWER ${kind} name)
        _engine_camera_variants(${kind} ${target}-${name}-cameras ${programs})
        engine_stage_shaders(${target} ${target}-${name}-cameras)
    endforeach()
endfunction()

# Screen-space reflections. Pair with Quality::screenReflections and engine_stage_photometric.
# See docs/reflections.md.
function(engine_stage_reflections target)
    engine_stage_shaders(${target} engine-reflection-shaders)
endfunction()

# Quality::virtualGeometry. engine_stage_photometric stages these too. See docs/virtual-geometry.md.
function(engine_stage_virtual_geometry target)
    engine_stage_shaders(${target} engine-virtual-geometry-shaders)
    engine_stage_shaders(${target} engine-depth-pyramid-shaders)
endfunction()

# Quality::occlusionCulling. engine_stage_photometric stages these too. See docs/culling.md.
function(engine_stage_occlusion_culling target)
    engine_stage_shaders(${target} engine-occlusion-culling-shaders)
    engine_stage_shaders(${target} engine-depth-pyramid-shaders)
endfunction()

# Finish::bloomFilter pyramid. Pair with Quality::bloomPyramid and engine_stage_output.
function(engine_stage_bloom target)
    engine_stage_shaders(${target} engine-bloom-shaders)
endfunction()

# Finish::defocus in layers. Pair with Quality::focusBlur and engine_stage_output. See docs/game-optics.md.
function(engine_stage_focus target)
    engine_stage_shaders(${target} engine-focus-shaders)
endfunction()

# Effects::outlines. Pair with Quality::outlineSamples. See docs/outlines.md.
function(engine_stage_outlines target)
    engine_stage_shaders(${target} engine-outline-shaders)
endfunction()

# Effects::debugDraw. Pair with Quality::debugDraw. See docs/debug-draw.md.
function(engine_stage_debug_draw target)
    engine_stage_shaders(${target} engine-debug-draw-shaders)
endfunction()

# Ambient occlusion. Pair with Quality::ambientOcclusion, and stage host surface shaders with
# engine_stage_material(... OCCLUSION). See docs/ambient-occlusion.md.
function(engine_stage_ambient_occlusion target)
    engine_stage_shaders(${target} engine-ambient-occlusion-shaders)
endfunction()

# Effects::contactShadows. Pair with Quality::contactShadows. See docs/contact-shadows.md.
function(engine_stage_contact_shadows target)
    engine_stage_shaders(${target} engine-contact-shadow-shaders)
endfunction()

# Effects::rayShadows. Pair with Quality::rayShadows. Stages nothing for a browser. Builds a second version of each
# camera program with shadow pages, of those staged before and of those that follow. See docs/ray-traced-shadows.md.
function(engine_stage_ray_shadows target)
    get_property(staged TARGET ${target} PROPERTY ENGINE_RAY_GROUPS SET)
    if(NOT EMSCRIPTEN AND NOT staged)
        set_property(TARGET ${target} PROPERTY ENGINE_RAY_GROUPS 0)
        engine_stage_shaders(${target} engine-ray-shadow-shaders)
    endif()
endfunction()

# Vulkan full tracing uses inline ray queries and indexed texture descriptors.
# Direct3D already stages these programs with the corresponding camera groups.
function(engine_stage_ray_transport target)
    if(TARGET engine-ray-transport-shaders OR TARGET RaySynapse::engine-ray-transport-shaders)
        engine_stage_shaders(${target} engine-ray-transport-shaders)
    endif()
endfunction()

function(engine_stage_joint_filtering target)
    engine_stage_shaders(${target} engine-joint-filtering-shaders)
endfunction()

function(engine_stage_page_filters target)
    engine_stage_shaders(${target} engine-page-filter-shaders)
endfunction()

# Keep the original camera arithmetic for Direct3D materials when no
# reflection, local atlas or indirect surface is requested.
function(_engine_material_camera output directory name source)
    _engine_is_vulkan(_vulkan)
    engine_shader(camera "${directory}" "${name}" "${source}" psScene fragment ${ARGN})
    if(NOT EMSCRIPTEN AND NOT _vulkan)
        engine_shader(plain "${directory}" "plain-${name}" "${source}" psScene fragment ${ARGN} -DPLAIN_MATERIAL=1)
        list(APPEND camera "${plain}")
    endif()
    set(${output} "${camera}" PARENT_SCOPE)
endfunction()

# Whether a host shader or a file it includes may discard. Then its camera program cannot test depth
# early. Counts a file it cannot find as one that does. Configures again when one of them changes.
function(_engine_shader_discards output source)
    set(${output} FALSE PARENT_SCOPE)
    set(files "${source}")
    set(seen "")
    while(files)
        list(POP_FRONT files file)
        if(file IN_LIST seen)
            continue()
        endif()
        list(APPEND seen "${file}")
        if(NOT EXISTS "${file}")
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
        file(READ "${file}" text)
        string(REGEX REPLACE "//[^\n]*" "" text "${text}")
        if(text MATCHES "(^|[^A-Za-z0-9_])(discard|clip|import|__include|asm|spirv_asm)([^A-Za-z0-9_]|$)")
            set(${output} TRUE PARENT_SCOPE)
            return()
        endif()
        cmake_path(GET file PARENT_PATH folder)
        string(REGEX MATCHALL "#[ \t]*include[^\n]*" includes "${text}")
        foreach(include IN LISTS includes)
            string(REGEX REPLACE ".*[\"<]([^\">]*)[\">].*" "\\1" name "${include}")
            set(found "${folder}/${name}")
            if(NOT EXISTS "${found}")
                set(found "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../${name}")
            endif()
            cmake_path(NORMAL_PATH found)
            list(APPEND files "${found}")
        endforeach()
    endwhile()
endfunction()

# The text of a host shader and the files it includes, without comments. Configures again when one of them changes.
function(_engine_shader_text output source)
    set(all "")
    set(files "${source}")
    set(seen "")
    while(files)
        list(POP_FRONT files file)
        if(file IN_LIST seen OR NOT EXISTS "${file}")
            continue()
        endif()
        list(APPEND seen "${file}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
        file(READ "${file}" text)
        string(REGEX REPLACE "//[^\n]*" "" text "${text}")
        string(APPEND all "${text}\n")
        cmake_path(GET file PARENT_PATH folder)
        string(REGEX MATCHALL "#[ \t]*include[^\n]*" includes "${text}")
        foreach(include IN LISTS includes)
            string(REGEX REPLACE ".*[\"<]([^\">]*)[\">].*" "\\1" name "${include}")
            set(found "${folder}/${name}")
            cmake_path(NORMAL_PATH found)
            list(APPEND files "${found}")
        endforeach()
    endwhile()
    set(${output} "${all}" PARENT_SCOPE)
endfunction()

# How many of Quality::hostPictures a host shader or a file it includes reads: 0, 1 or 2.
function(_engine_shader_pictures output source)
    _engine_shader_text(text "${source}")
    set(count 0)
    if(text MATCHES "(^|[^A-Za-z0-9_])hostPicture1([^A-Za-z0-9_]|$)")
        set(count 2)
    elseif(text MATCHES "(^|[^A-Za-z0-9_])hostPicture0([^A-Za-z0-9_]|$)")
        set(count 1)
    endif()
    set(${output} ${count} PARENT_SCOPE)
endfunction()

# Whether a host shader or a file it includes calls behind or behindAlong. See docs/shaders.md.
function(_engine_shader_behind output source)
    _engine_shader_text(text "${source}")
    if(text MATCHES "(^|[^A-Za-z0-9_])(behind|behindAlong)[ \t\r\n]*\\(")
        set(${output} TRUE PARENT_SCOPE)
    else()
        set(${output} FALSE PARENT_SCOPE)
    endif()
endfunction()

# Compile a host's surface shader for every pass that draws it. NAME goes into
# Quality::shaders. FILTERS lists the PageFilter programs to build, soft by default.
# SOURCE defines materialSurface and materialColor. VERTEX also compiles its
# materialVertex into the camera, sun map and shadow page vertex programs. OCCLUSION also builds
# the programs that Quality::ambientOcclusion draws with. LOBES builds the programs that keep the glass, sheen,
# coat and the other MaterialLobes of a material with this shader, for Quality::lobes. See docs/shaders.md and
# docs/ambient-occlusion.md.
function(engine_stage_material target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "VERTEX;OCCLUSION;LOBES" "NAME;SOURCE" "FILTERS")
    if(NOT arg_NAME MATCHES "^[a-z0-9_]+$" OR NOT arg_SOURCE OR arg_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "Use engine_stage_material(<target> NAME <a-z0-9_> SOURCE <file.slang> [VERTEX] [FILTERS soft compact hard] [OCCLUSION] [LOBES])")
    endif()
    if(arg_NAME STREQUAL "terrain_layers" AND NOT ENGINE_STAGING_TERRAIN_LAYERS)
        message(FATAL_ERROR "terrain_layers is the engine's terrain layer program. Stage it with "
                            "engine_stage_terrain_layers(${target}) or give your shader another NAME")
    endif()
    cmake_path(ABSOLUTE_PATH arg_SOURCE BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    if(NOT EXISTS "${arg_SOURCE}")
        message(FATAL_ERROR "Missing host shader ${arg_SOURCE}")
    endif()
    if(NOT arg_FILTERS)
        set(arg_FILTERS soft)
    endif()
    set(shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/${target}-materials")
    set(include "${dir}/${arg_NAME}")
    file(CONFIGURE OUTPUT "${include}/host-material.slang" CONTENT "#include \"@arg_SOURCE@\"\n" @ONLY)
    cmake_path(GET arg_SOURCE PARENT_PATH folder)
    file(GLOB ENGINE_SHADER_DEPENDS CONFIGURE_DEPENDS "${folder}/*.slang")
    list(APPEND ENGINE_SHADER_DEPENDS "${include}/host-material.slang")
    set(options -DPHOTOMETRIC=1 -DMATERIAL=1 -I "${include}")
    set(pages -DSHADOW_PAGES=1 -DCENTER_PAGES=1)
    set(stem "material-${arg_NAME}")
    set(cut "")
    _engine_shader_discards(discards "${arg_SOURCE}")
    # A shader that looks behind its surface draws after the solid scene, so it cannot draw its depth first.
    _engine_shader_behind(behind "${arg_SOURCE}")
    if(behind)
        set(discards TRUE)
        file(CONFIGURE OUTPUT "${dir}/${stem}-behind.txt" CONTENT "This surface shader calls behind or behindAlong.\n")
        list(APPEND cut "${dir}/${stem}-behind.txt")
        engine_stage_shaders(${target} engine-behind-shaders)
    elseif(NOT EMSCRIPTEN)
        add_custom_target(${target}-${stem}-no-behind ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
            "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-behind.txt" VERBATIM)
    endif()
    _engine_is_vulkan(_vulkan)
    if(NOT EMSCRIPTEN AND NOT _vulkan)
        if(discards)
            # The Pipeline draws depth first where it finds this program. Remove one from an earlier build.
            add_custom_target(${target}-${stem}-no-depth ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cut-depth-ps.dxil" VERBATIM)
        else()
            engine_shader(cut "${dir}" ${stem}-cut-depth-ps "${shaders}/transport.slang" psCutDepth fragment
                          ${options} ${pages} -DCUT_DEPTH=1)
            list(APPEND options -DEARLY_DEPTH=1)
        endif()
        # The camera program up to the surface it finds, for Quality::screenReflections.
        set(record ${options} ${pages} -DSURFACE_ONLY=1)
        if(behind)
            list(APPEND record -DSEES_BEHIND=1)
        endif()
        engine_shader(surface "${dir}" ${stem}-surface-ps "${shaders}/transport.slang" psScene fragment ${record})
        list(APPEND cut "${surface}")
    else()
        # The grouped profile records which shaders cut no holes and can draw depth first.
        if(NOT discards)
            set(cut "${dir}/${stem}-solid.txt")
            file(CONFIGURE OUTPUT "${cut}" CONTENT "This surface shader never discards.\n")
        elseif(_vulkan)
            add_custom_target(${target}-${stem}-no-solid ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-solid.txt" VERBATIM)
        endif()
    endif()
    if(_vulkan AND NOT behind)
        engine_shader(depth "${dir}" ${stem}-cut-depth-ps "${shaders}/transport.slang" psCutDepth fragment
                      ${options} ${pages} -DCUT_DEPTH=1)
        list(APPEND cut "${depth}")
    endif()
    # What the shader reads of Quality::hostPictures, so that the Pipeline can name a missing one.
    _engine_shader_pictures(pictures "${arg_SOURCE}")
    if(pictures AND arg_LOBES)
        message(FATAL_ERROR "${arg_NAME} reads hostPicture0 or hostPicture1, whose place the lobe maps take. Leave out "
                            "LOBES, or give the material's own textures instead of host pictures")
    endif()
    if(pictures)
        file(CONFIGURE OUTPUT "${dir}/${stem}-pictures.txt" CONTENT "@pictures@\n" @ONLY)
        list(APPEND cut "${dir}/${stem}-pictures.txt")
    elseif(NOT EMSCRIPTEN)
        add_custom_target(${target}-${stem}-no-pictures ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
            "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-pictures.txt" VERBATIM)
    endif()
    set(camera ${options})
    if(behind)
        list(APPEND camera -DBEHIND=1)
    endif()
    engine_shader(light "${dir}" ${stem}-light-ps "${shaders}/transport.slang" psLight fragment ${options})
    _engine_material_camera(scene "${dir}" ${stem}-scene-ps "${shaders}/transport.slang" ${camera})
    engine_shader(page "${dir}" ${stem}-page-ps "${shaders}/shadow-pages.slang" psPage fragment
                  -DPAGE_CAST=1 -DMATERIAL=1 -I "${include}")
    set(files "${light}" "${scene}" "${page}" ${cut})
    engine_material_vertex(files "${target}" "${dir}" "${stem}" "${arg_SOURCE}" "${include}" ${arg_VERTEX})
    foreach(filter IN LISTS arg_FILTERS)
        if(filter STREQUAL "soft")
            _engine_material_camera(ps "${dir}" ${stem}-center-pages-ps "${shaders}/transport.slang"
                          ${camera} ${pages})
        elseif(filter STREQUAL "compact")
            _engine_material_camera(ps "${dir}" ${stem}-compact-pages-ps "${shaders}/transport.slang"
                          ${camera} ${pages} -DPAGE_FILTER=1)
        elseif(filter STREQUAL "hard")
            _engine_material_camera(ps "${dir}" ${stem}-hard-pages-ps "${shaders}/transport.slang"
                          ${camera} ${pages} -DPAGE_FILTER=2)
        else()
            message(FATAL_ERROR "Unknown page filter ${filter}. Use soft, compact or hard")
        endif()
        list(APPEND files "${ps}")
    endforeach()
    if(arg_OCCLUSION)
        _engine_material_camera(scene "${dir}" ${stem}-occlusion-scene-ps "${shaders}/transport.slang"
                      ${camera} -DOCCLUSION=1)
        _engine_material_camera(center "${dir}" ${stem}-occlusion-center-pages-ps "${shaders}/transport.slang" ${camera} ${pages} -DOCCLUSION=1)
        list(APPEND files "${scene}" "${center}")
    endif()
    if(arg_LOBES)
        # Lobes draw with the soft page filter alone. They always carry the occlusion term, as the stock ones do. They
        # may discard, so they do not test their depth early. The browser has a set for each way to bind the maps.
        set(lobes ${camera} -DLOBES=1 -DOCCLUSION=1)
        list(REMOVE_ITEM lobes -DEARLY_DEPTH=1)
        set(sets "lobes-")
        if(EMSCRIPTEN OR _vulkan)
            list(APPEND sets "lobes-packed-")
        endif()
        foreach(prefix IN LISTS sets)
            set(maps "")
            if(EMSCRIPTEN OR _vulkan)
                set(maps -DLOBE_NO_COAT=1)
                if(prefix STREQUAL "lobes-packed-")
                    set(maps -DLOBE_PACKED=1)
                endif()
            endif()
            engine_shader(scene "${dir}" ${stem}-${prefix}scene-ps "${shaders}/transport.slang" psScene fragment ${lobes} ${maps})
            engine_shader(center "${dir}" ${stem}-${prefix}center-pages-ps "${shaders}/transport.slang" psScene fragment
                          ${lobes} ${pages} ${maps})
            list(APPEND files "${scene}" "${center}")
        endforeach()
    elseif(NOT EMSCRIPTEN AND NOT _vulkan)
        # The Pipeline draws the lobes where it finds these programs. Remove those from an earlier build.
        add_custom_target(${target}-${stem}-no-lobes ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
            "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-lobes-scene-ps.dxil"
            "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-lobes-center-pages-ps.dxil" VERBATIM)
    endif()
    add_custom_target(${target}-${stem} DEPENDS ${files})
    set_property(TARGET ${target}-${stem} PROPERTY FILES "${files}")
    engine_stage_shaders(${target} ${target}-${stem})
endfunction()

# Transmission, sheen, specular, ior and glTF anisotropy. Pair with Quality::lobes.
function(engine_stage_lobes target)
    engine_stage_shaders(${target} engine-lobe-shaders)
endfunction()

# The blur of light under skin, wax and marble. Pair with Quality::scatterBlur and engine_stage_lobes, and call
# it before engine_stage_diffuse_grid or engine_stage_baked_light.
function(engine_stage_scatter target)
    engine_stage_shaders(${target} engine-scatter-shaders)
endfunction()

# The engine's terrain layer program, Quality::shaders name terrain_layers, for
# Pipeline::setTerrainLayers. FILTERS as engine_stage_material. See docs/terrain.md.
function(engine_stage_terrain_layers target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "FILTERS")
    if(arg_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "Use engine_stage_terrain_layers(<target> [FILTERS soft compact hard])")
    endif()
    set(shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    set(ENGINE_STAGING_TERRAIN_LAYERS TRUE)
    if(arg_FILTERS)
        engine_stage_material(${target} NAME terrain_layers SOURCE "${shaders}/terrain-layers.slang"
                              FILTERS ${arg_FILTERS})
    else()
        engine_stage_material(${target} NAME terrain_layers SOURCE "${shaders}/terrain-layers.slang")
    endif()
endfunction()

# Vertex programs for a host shader that defines materialVertex. Without VERTEX, remove
# programs an earlier build staged beside a Windows player on every build, so the Pipeline
# does not use them.
function(engine_material_vertex list target dir stem source include vertex)
    _engine_is_vulkan(_vulkan)
    set(shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    file(READ "${source}" text)
    set(defines FALSE)
    if(text MATCHES "void[ \t\r\n]+materialVertex[ \t\r\n]*\\(")
        set(defines TRUE)
    endif()
    if(NOT vertex)
        if(defines)
            message(WARNING "${source} defines materialVertex. Add VERTEX to engine_stage_material to run it")
        endif()
        if(_vulkan)
            add_custom_target(${target}-${stem}-no-vertex ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-scene-vs.spv"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-light-vs.spv"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-page-vs.spv"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cluster-scene-vs.spv"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cluster-page-vs.spv" VERBATIM)
        elseif(NOT EMSCRIPTEN)
            add_custom_target(${target}-${stem}-no-vertex ALL COMMAND "${CMAKE_COMMAND}" -E rm -f
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-scene-vs.dxil"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-light-vs.dxil"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-page-vs.dxil"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cluster-scene-vs.dxil"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cluster-layer-vs.dxil"
                "$<TARGET_FILE_DIR:${target}>/shaders/${stem}-cluster-page-vs.dxil" VERBATIM)
        endif()
        return()
    endif()
    if(NOT defines)
        message(FATAL_ERROR "${source} has no materialVertex function. Define void materialVertex("
                            "MaterialVertexInput i, inout MaterialVertex v) or remove VERTEX")
    endif()
    set(options -DPHOTOMETRIC=1 -DMATERIAL=1 -DMATERIAL_VERTEX=1 -I "${include}")
    set(camera ${options})
    if(NOT EMSCRIPTEN AND NOT _vulkan)
        list(APPEND camera -DPRECISE_CAMERA=1) # Matches physical-scene-vs.
    endif()
    engine_shader(scene "${dir}" ${stem}-scene-vs "${shaders}/transport.slang" vsScene vertex ${camera})
    engine_shader(light "${dir}" ${stem}-light-vs "${shaders}/transport.slang" vsLight vertex ${options})
    engine_shader(page "${dir}" ${stem}-page-vs "${shaders}/shadow-pages.slang" vsPage vertex
                  -DPAGE_CAST=1 -DMATERIAL=1 -DMATERIAL_VERTEX=1 -I "${include}")
    # The same for Quality::virtualGeometry.
    engine_shader(clusterScene "${dir}" ${stem}-cluster-scene-vs "${shaders}/transport.slang" vsScene vertex
                  ${camera} -DCLUSTERS=1)
    if(NOT EMSCRIPTEN AND NOT _vulkan)
        engine_shader(clusterLayer "${dir}" ${stem}-cluster-layer-vs "${shaders}/transport.slang" vsScene vertex
                      ${camera} -DCLUSTERS=1 -DCLUSTER_LAYER=1)
        list(APPEND clusterScene "${clusterLayer}")
    endif()
    engine_shader(clusterPage "${dir}" ${stem}-cluster-page-vs "${shaders}/shadow-pages.slang" vsPage vertex
                  -DPAGE_CAST=1 -DMATERIAL=1 -DMATERIAL_VERTEX=1 -DCLUSTERS=1 -I "${include}")
    set(${list} ${${list}} "${scene}" "${light}" "${page}" "${clusterScene}" "${clusterPage}" PARENT_SCOPE)
endfunction()

function(engine_stage_differential_motion target)
    engine_stage_shaders(${target} engine-differential-motion-shaders)
endfunction()

function(engine_stage_photometric_cutouts target)
    engine_stage_shaders(${target} engine-physical-cutout-shaders ${ARGN})
endfunction()

function(engine_stage_atmosphere_cutouts target)
    engine_stage_shaders(${target} engine-atmosphere-cutout-shaders ${ARGN})
endfunction()

# Standalone vk::ParticleBatch, with optional collision and event support.
function(engine_stage_particles target)
    _engine_is_vulkan(_vulkan)
    if(NOT _vulkan)
        message(FATAL_ERROR "engine_stage_particles requires ENGINE_VULKAN or a Vulkan RaySynapse SDK")
    endif()
    if(ARGC GREATER 1 AND (NOT ARGC EQUAL 2 OR NOT ARGV1 STREQUAL "INTERACTIONS"))
        message(FATAL_ERROR "Expected engine_stage_particles(target [INTERACTIONS])")
    endif()
    engine_stage_shaders(${target} engine-particle-shaders)
    if(ARGC EQUAL 2)
        engine_stage_shaders(${target} engine-particle-interaction-shaders)
    endif()
endfunction()

function(engine_stage_bend target)
    engine_stage_shaders(${target} engine-bend-shaders)
endfunction()

function(engine_stage_skinning target)
    engine_stage_shaders(${target} engine-skinning-shaders)
endfunction()

function(engine_stage_culling target)
    engine_stage_shaders(${target} engine-culling-shaders)
endfunction()

# Stage the two sample-count variants from the consuming project's Slang file.
function(engine_stage_resolve target source)
    get_filename_component(program "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${program}" OR IS_DIRECTORY "${program}")
        message(FATAL_ERROR "Missing Slang resolve program: ${program}")
    endif()
    get_filename_component(folder "${program}" DIRECTORY)
    set(shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    set(out "${CMAKE_CURRENT_BINARY_DIR}/${target}-resolve")
    file(MAKE_DIRECTORY "${out}")
    file(CONFIGURE OUTPUT "${out}/resolve-user.slang" CONTENT "#include \"${program}\"\n" @ONLY)
    set(flags -I "${out}" -I "${shaders}" -DCUSTOM_RESOLVE=1 -DPHOTOMETRIC=1)
    engine_shader(one "${out}" custom-resolve-ps "${shaders}/resolve.slang" psResolve fragment ${flags})
    engine_shader(four "${out}" custom-resolve4-ps "${shaders}/resolve.slang" psResolve fragment
                  ${flags} -DFOUR_SAMPLES=1)
    file(GLOB files CONFIGURE_DEPENDS "${folder}/*.slang")
    foreach(output IN ITEMS "${one}" "${four}")
        add_custom_command(OUTPUT "${output}" APPEND DEPENDS "${out}/resolve-user.slang" "${program}" ${files} ${ARGN})
    endforeach()
    add_custom_target(${target}-resolve-shaders DEPENDS "${one}" "${four}")
    set_property(TARGET ${target}-resolve-shaders PROPERTY FILES "${one};${four}")
    engine_stage_shaders(${target} ${target}-resolve-shaders)
endfunction()

# One application-authored program per shader directory. The include wrapper
# keeps host file names out of the engine shaders and works with spaces.
function(engine_stage_field target source)
    engine_stage_field_program(${target} "${source}" field-step ${ARGN})
endfunction()

function(engine_stage_field_graph target source)
    engine_stage_field_program(${target} "${source}" field-graph ${ARGN})
endfunction()

function(engine_stage_field_program target source entry)
    get_filename_component(program "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${program}" OR IS_DIRECTORY "${program}")
        message(FATAL_ERROR "Missing Slang field program: ${program}")
    endif()
    get_filename_component(folder "${program}" DIRECTORY)
    set(shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    set(out "${CMAKE_CURRENT_BINARY_DIR}/${target}-field")
    file(MAKE_DIRECTORY "${out}")
    file(CONFIGURE OUTPUT "${out}/field-user.slang" CONTENT "#include \"${program}\"\n" @ONLY)
    set(flags -I "${out}" -I "${shaders}" -DFIELD_PROGRAM=1)
    engine_shader(step "${out}" "${entry}" "${shaders}/${entry}.slang" csField compute ${flags})
    engine_shader(one "${out}" field-resolve-ps "${shaders}/resolve.slang" psResolve fragment
                  ${flags} -DPHOTOMETRIC=1)
    engine_shader(four "${out}" field-resolve4-ps "${shaders}/resolve.slang" psResolve fragment
                  ${flags} -DPHOTOMETRIC=1 -DFOUR_SAMPLES=1)
    file(GLOB files CONFIGURE_DEPENDS "${folder}/*.slang")
    foreach(output IN ITEMS "${step}" "${one}" "${four}")
        add_custom_command(OUTPUT "${output}" APPEND DEPENDS "${out}/field-user.slang" "${program}" ${files} ${ARGN})
    endforeach()
    add_custom_target(${target}-field-shaders DEPENDS "${step}" "${one}" "${four}")
    set_property(TARGET ${target}-field-shaders PROPERTY FILES "${step};${one};${four}")
    engine_stage_shaders(${target} ${target}-field-shaders)
endfunction()
