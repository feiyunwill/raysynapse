# Shared by the stock forward pass and host pipelines. Passes may add -D flags.
function(engine_shader output directory name source entry stage)
    find_program(SLANGC slangc REQUIRED NO_CMAKE_FIND_ROOT_PATH)
    set(loops)
    set(finish)
    if(EMSCRIPTEN)
        set(format wgsl)
        set(flags -DWEB=1)
        # A browser guards Slang's open loops with a counter of its own, which GPUs run slower.
        find_program(ENGINE_NODE node REQUIRED NO_CMAKE_FIND_ROOT_PATH)
        set(loops "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/plain-loops.mjs")
        set(finish COMMAND "${ENGINE_NODE}" "${loops}" "${directory}/${name}.${format}")
    elseif(ENGINE_EXPERIMENTAL_VULKAN)
        # Share the explicit sets and pipeline constants of the WEB profile. Slang's HLSL
        # semantics subtract the draw base. Our indices include firstInstance and firstVertex.
        set(format spv)
        set(profile spirv_1_3)
        if(entry STREQUAL "rayPass" AND ("-DFIRST=1" IN_LIST ARGN OR "-DEDGE=1" IN_LIST ARGN))
            # First and edge use ray queries. Only their cutout variants index maps.
            set(profile spirv_1_4+spvRayQueryKHR)
            if("-DCUTOUTS=1" IN_LIST ARGN)
                string(APPEND profile "+spvShaderNonUniformEXT")
            endif()
        elseif(entry STREQUAL "psScene" AND "-DRAY=1" IN_LIST ARGN)
            set(profile spirv_1_4+spvRayQueryKHR+spvShaderNonUniformEXT)
        endif()
        set(flags -profile ${profile} -DWEB=1 -DENGINE_EXPERIMENTAL_VULKAN=1
            -DSV_InstanceID=SV_VulkanInstanceID -DSV_VertexID=SV_VulkanVertexID)
    else()
        set(format dxil)
        set(flags -profile sm_6_5)
    endif()
    set(shaderTarget "${format}")
    if(ENGINE_EXPERIMENTAL_VULKAN)
        set(shaderTarget spirv)
    endif()
    set(file "${directory}/${name}.${format}")
    # Track actual includes for native Ninja builds. A change to a single
    # cloud kernel should not recompile every material and ray variant.
    set(depOptions)
    set(depCommand)
    set(shaderOutput "${file}")
    if(CMAKE_GENERATOR STREQUAL "Ninja" AND NOT EMSCRIPTEN)
        # Slang escapes drive letters in the target name. Keep the output
        # relative so CMake and Ninja agree on the left side of the depfile.
        file(RELATIVE_PATH shaderOutput "${CMAKE_CURRENT_BINARY_DIR}" "${file}")
        set(deps "${source}")
        set(depOptions -depfile "${file}.d")
        set(depCommand DEPFILE "${file}.d")
    else()
        get_filename_component(folder "${source}" DIRECTORY)
        file(GLOB deps CONFIGURE_DEPENDS "${folder}/*.slang" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders/*.slang"
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../materials/*.slang")
    endif()
    cmake_path(GET file PARENT_PATH place) # A name can begin with a folder.
    set(options -target "${shaderTarget}" -matrix-layout-column-major -O2 ${flags} ${ARGN})
    if(RAYSYNAPSE_EXPERIMENTAL_SUN_FILTER AND source MATCHES "/transport[.]slang$" AND
       "-DDIFFUSE_GRID=1" IN_LIST ARGN AND "-DPHOTOMETRIC=1" IN_LIST ARGN AND entry STREQUAL "psScene")
        list(APPEND options -DRAYSYNAPSE_EXPERIMENTAL_SUN_FILTER=1)
    endif()
    if(RAYSYNAPSE_EXPERIMENTAL_PANEL_GI AND (source MATCHES "/ambient-occlusion[.]slang$" OR
       (source MATCHES "/transport[.]slang$" AND "-DDIFFUSE_GRID=1" IN_LIST ARGN AND "-DOCCLUSION=1" IN_LIST ARGN)))
        list(APPEND options -DRAYSYNAPSE_EXPERIMENTAL_PANEL_GI=1)
    endif()
    # A host can ask how a program is compiled, to compile the surface shaders of others the same way.
    set_property(GLOBAL PROPERTY "ENGINE_RECIPE_${file}" "${name};${source};${entry};${stage};${options}")
    add_custom_command(OUTPUT "${file}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${place}"
        COMMAND "${SLANGC}" "${source}" -stage "${stage}" -entry "${entry}"
            -I "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.." ${options} ${depOptions} -o "${shaderOutput}"
        ${finish}
        DEPENDS ${deps} ${loops} ${ENGINE_SHADER_DEPENDS} ${depCommand} VERBATIM)
    # Optional camera sampling for temporal upscalers. Store recipes only; an
    # absent option neither compiles nor downloads a changed camera program.
    # One-sample cameras retain their ordinary output unless the blended
    # variant explicitly asks for reactive/coverage masks.
    if((entry STREQUAL "psScene" OR entry STREQUAL "psCutDepth") AND "-DPHOTOMETRIC=1" IN_LIST ARGN)
        set(upscale TRUE)
        foreach(option IN ITEMS UPSCALE_CAMERA UPSCALE_BLEND RAY SURFACE_ONLY SAMPLE_CUTOUTS JOINT_FILTER)
            if("-D${option}=1" IN_LIST ARGN)
                set(upscale FALSE)
            endif()
        endforeach()
        if(upscale)
            set_property(GLOBAL PROPERTY "ENGINE_UPSCALE_${file}" "${name};${source};${entry};${stage};${ARGN}")
            set_property(GLOBAL PROPERTY "ENGINE_UPSCALE_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
            if(entry STREQUAL "psScene" AND NOT "-DSCATTER=1" IN_LIST ARGN)
                set_property(GLOBAL PROPERTY "ENGINE_UPSCALE_BLEND_${file}" "${name};${source};${entry};${stage};${ARGN}")
                set_property(GLOBAL PROPERTY "ENGINE_UPSCALE_BLEND_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
            endif()
        endif()
    endif()
    # Remember the exact camera recipe, including host shader includes. Only an
    # explicitly staged target will build and package its grid variants.
    if(entry STREQUAL "psScene" AND "-DPHOTOMETRIC=1" IN_LIST ARGN AND NOT "-DBARE_CAMERA=1" IN_LIST ARGN AND
       NOT "-DINDIRECT_SURFACES=1" IN_LIST ARGN AND NOT "-DRAY=1" IN_LIST ARGN AND NOT "-DRAY_SHADOWS=1" IN_LIST ARGN AND
       NOT "-DDIFFUSE_GRID=1" IN_LIST ARGN AND NOT "-DPLAIN_MATERIAL=1" IN_LIST ARGN AND
       NOT "-DBAKED_LIGHT=1" IN_LIST ARGN AND NOT "-DSURFACE_ONLY=1" IN_LIST ARGN)
        set_property(GLOBAL PROPERTY "ENGINE_GRID_${file}" "${name};${source};${entry};${stage};${ARGN}")
        set_property(GLOBAL PROPERTY "ENGINE_GRID_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
    endif()
    # Ray-traced shadows take time in every pixel even while they are off, so only the cameras of a target that
    # stages them read rays. See engine_stage_ray_shadows. The bare program of a stock camera comes along.
    if(NOT EMSCRIPTEN AND
       entry STREQUAL "psScene" AND "-DPHOTOMETRIC=1" IN_LIST ARGN AND "-DCENTER_PAGES=1" IN_LIST ARGN AND
       NOT "-DBARE_CAMERA=1" IN_LIST ARGN AND NOT "-DSURFACE_ONLY=1" IN_LIST ARGN AND NOT "-DRAY_SHADOWS=1" IN_LIST ARGN AND
       NOT "-DUPSCALE_CAMERA=1" IN_LIST ARGN AND
       NOT "-DSKY=1" IN_LIST ARGN AND NOT "-DWEATHER=1" IN_LIST ARGN) # These come last, for the cameras with rays too.
        set_property(GLOBAL PROPERTY "ENGINE_RAYS_${file}" "${name};${source};${entry};${stage};${ARGN}")
        set_property(GLOBAL PROPERTY "ENGINE_RAYS_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
    endif()
    # Baked light adds vertex values, so it needs a variant of both camera stages. Skip the
    # programs of settings that Quality::bakedLight refuses.
    set(eligible FALSE)
    if(entry STREQUAL "psScene" AND "-DPHOTOMETRIC=1" IN_LIST ARGN AND NOT "-DRAY_SHADOWS=1" IN_LIST ARGN)
        set(eligible TRUE)
        if("-DSHADOW_PAGES=1" IN_LIST ARGN AND NOT "-DCENTER_PAGES=1" IN_LIST ARGN)
            set(eligible FALSE)
        endif()
    elseif(entry STREQUAL "vsScene" AND NOT "-DSHADOW_PAGES=1" IN_LIST ARGN)
        if(EMSCRIPTEN OR ENGINE_EXPERIMENTAL_VULKAN OR "-DPRECISE_CAMERA=1" IN_LIST ARGN)
            set(eligible TRUE)
        endif()
    endif()
    foreach(option IN ITEMS BAKED_LIGHT DIFFUSE_GRID INDIRECT_SURFACES RAY PLAIN_MATERIAL JOINT_FILTER
            SAMPLE_CUTOUTS DIFFERENTIAL_MOTION BARE_CAMERA SURFACE_ONLY)
        if("-D${option}=1" IN_LIST ARGN)
            set(eligible FALSE)
        endif()
    endforeach()
    if(eligible)
        set_property(GLOBAL PROPERTY "ENGINE_BAKED_${file}" "${name};${source};${entry};${stage};${ARGN}")
        set_property(GLOBAL PROPERTY "ENGINE_BAKED_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
    endif()
    # The air of the open sky, and that with rain, snow and wet ground: a variant of every camera pixel program, of grid and
    # baked ones too, of the fog, fire and smoke that stand in this air, and of the rays that meet what the sun lights. So all
    # other games keep theirs. In the browser one variant serves both, and a pipeline constant leaves out what a frame does
    # not need. See _engine_air_programs.
    if((ENGINE_SHADER_IN_AIR OR (entry STREQUAL "psScene" AND "-DPHOTOMETRIC=1" IN_LIST ARGN)) AND NOT "-DRAY=1" IN_LIST ARGN AND
       NOT "-DATMOSPHERE=1" IN_LIST ARGN AND NOT "-DWEATHER=1" IN_LIST ARGN AND NOT "-DSKY=1" IN_LIST ARGN)
        set(kinds SKY WEATHER)
        if(EMSCRIPTEN)
            set(kinds WEATHER)
        endif()
        foreach(kind IN LISTS kinds)
            set_property(GLOBAL PROPERTY "ENGINE_${kind}_${file}" "${name};${source};${entry};${stage};${ARGN}")
            set_property(GLOBAL PROPERTY "ENGINE_${kind}_DEPS_${file}" "${ENGINE_SHADER_DEPENDS}")
        endforeach()
    endif()
    # On Windows a stock camera with shadow pages has a second program for frames where only the
    # sun casts a shadow. The browser leaves the same code out with a pipeline constant.
    if(NOT EMSCRIPTEN AND NOT ENGINE_EXPERIMENTAL_VULKAN AND entry STREQUAL "psScene" AND "-DCENTER_PAGES=1" IN_LIST ARGN)
        set(extra ${ARGN})
        list(FILTER extra INCLUDE REGEX "^-D(MATERIAL|LOBES|SAMPLE_CUTOUTS|BARE_CAMERA|SURFACE_ONLY|SKY|WEATHER|UPSCALE_CAMERA|UPSCALE_BLEND)=1$")
        if(NOT extra)
            engine_shader(bare "${directory}" "bare-${name}" "${source}" "${entry}" "${stage}" ${ARGN} -DBARE_CAMERA=1)
            list(APPEND file "${bare}")
        endif()
    endif()
    set(${output} "${file}" PARENT_SCOPE)
endfunction()
