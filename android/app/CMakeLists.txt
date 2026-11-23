
cmake_minimum_required(VERSION 3.2)

set(CMAKE_CXX_STANDARD 14)

# ---------------------------------------------------------------------------------------------
# Frame generation is CLASSICAL (non-neural) Vulkan compute: optical flow plus motion-
# compensated synthesis. There are deliberately NO ML dependencies in this target — no ncnn, no
# ONNX, no RIFE or IFNet weights, no external DLLs. Shaders are GLSL compute sources under
# src/main/cpp/shaders, compiled to SPIR-V by glslangValidator and embedded as headers.
# ---------------------------------------------------------------------------------------------
set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/main/cpp/shaders")
set(SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders")

add_library(chiaki-jni SHARED
        src/main/cpp/chiaki-jni.c
        src/main/cpp/log.h
        src/main/cpp/log.c
        src/main/cpp/video-decoder.h
        src/main/cpp/video-decoder.c
        src/main/cpp/audio-decoder.h
        src/main/cpp/audio-decoder.c
        src/main/cpp/audio-output.h
        src/main/cpp/audio-output.cpp
        src/main/cpp/circular-fifo.hpp
        src/main/cpp/framegen-vulkan.cpp
        src/main/cpp/hwme-probe.cpp
        src/main/cpp/present-vulkan.cpp)

target_link_libraries(chiaki-jni chiaki-lib)

target_include_directories(chiaki-jni PRIVATE "${SHADER_GEN_DIR}")

find_library(ANDROID_LIB_LOG log)
find_library(ANDROID_LIB_MEDIANDK mediandk)
find_library(ANDROID_LIB_ANDROID android)
find_library(ANDROID_LIB_VULKAN vulkan)
# EGL/GLESv3 are for the hardware motion-estimation path only: the Adreno 650 exposes
# glTexEstimateMotionQCOM / glExtrapolateTex2DQCOM through GLES even though it does NOT expose
# VK_QCOM_image_processing, and the hardware estimator is ~10x cheaper than our shader solver.
# The video path itself stays Vulkan; this is a side context, not a replacement renderer.
find_library(ANDROID_LIB_EGL EGL)
find_library(ANDROID_LIB_GLESv3 GLESv3)
target_link_libraries(chiaki-jni
        "${ANDROID_LIB_LOG}" "${ANDROID_LIB_MEDIANDK}" "${ANDROID_LIB_ANDROID}" "${ANDROID_LIB_VULKAN}"
        "${ANDROID_LIB_EGL}" "${ANDROID_LIB_GLESv3}")

find_package (oboe REQUIRED CONFIG)
target_link_libraries(chiaki-jni oboe::oboe)

# ---------------------------------------------------------------------------------------------
# GLSL compute -> SPIR-V -> C header, at build time.
#
# Vulkan 1.1 target: glslangValidator's --target-env vulkan1.1 emits SPIR-V 1.3, which is what an
# Adreno 650 accepts. Inputs are GLSL 450 compute, so the SPIR-V magic 0x07230203 header can be
# identical, but we still generate a distinct array per shader and include each by name to keep
# the C++ side readable.
# ---------------------------------------------------------------------------------------------
find_program(GLSLANG_VALIDATOR glslangValidator HINTS "${ANDROID_NDK}/shader-tools/${ANDROID_HOST_TAG}")
if(NOT GLSLANG_VALIDATOR)
    # Fall back to a host glslangValidator (apt: glslang-tools). The output is target-agnostic
    # SPIR-V, so a host binary is fine.
    find_program(GLSLANG_VALIDATOR glslangValidator)
endif()

if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR "glslangValidator not found: shaders cannot be compiled to SPIR-V")
endif()
message(STATUS "framegen: glslangValidator = ${GLSLANG_VALIDATOR}")

# The classical optical-flow set actually needed by the Android pipeline.
set(FRAMEGEN_SHADERS
        of3_luma
        of3_downsample
        of3_gm_reduce
        of3_gm_prewarp
        of3_flow
        of3_expand
        wfg_synth
        fg_sel)

file(MAKE_DIRECTORY "${SHADER_GEN_DIR}")

foreach(shader ${FRAMEGEN_SHADERS})
    set(spv "${SHADER_GEN_DIR}/${shader}.spv")
    set(hdr "${SHADER_GEN_DIR}/${shader}_spv.h")
    add_custom_command(
            OUTPUT "${hdr}"
            COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.1 -o "${spv}" "${SHADER_SRC_DIR}/${shader}.comp"
            # NOTE: no quotes around the -D values. Gradle's CMake runner re-quotes the command,
            # which reached the script as a literal quote inside the path and made it look missing.
            COMMAND "${CMAKE_COMMAND}"
                    "-DSPV=${spv}" "-DHDR=${hdr}" "-DNAME=${shader}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
            DEPENDS "${SHADER_SRC_DIR}/${shader}.comp" "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
            COMMENT "Compiling ${shader}.comp -> SPIR-V (vulkan1.1)"
            VERBATIM)
    list(APPEND FRAMEGEN_HEADERS "${hdr}")
endforeach()

add_custom_target(framegen_shaders DEPENDS ${FRAMEGEN_HEADERS})

# --- present path shaders (Milestone 1) ------------------------------------------------------
# Two graphics stages: the fullscreen blit vertex shader and the current/blend fragment shader.
set(PRESENT_VERT_SPV "${SHADER_GEN_DIR}/pv_blit_vert.spv")
set(PRESENT_FRAG_SPV "${SHADER_GEN_DIR}/pv_blit_frag.spv")
set(PRESENT_VERT_HDR "${SHADER_GEN_DIR}/pv_vert.h")
set(PRESENT_FRAG_HDR "${SHADER_GEN_DIR}/pv_frag.h")

add_custom_command(
        OUTPUT "${PRESENT_VERT_HDR}" "${PRESENT_FRAG_HDR}"
        COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.1 -S vert
                -o "${PRESENT_VERT_SPV}" "${SHADER_SRC_DIR}/pv_blit.vert"
        COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.1 -S frag
                -o "${PRESENT_FRAG_SPV}" "${SHADER_SRC_DIR}/pv_blit.frag"
        COMMAND "${CMAKE_COMMAND}"
                "-DSPV=${PRESENT_VERT_SPV}" "-DHDR=${PRESENT_VERT_HDR}" "-DNAME=pv_blit_vert"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        COMMAND "${CMAKE_COMMAND}"
                "-DSPV=${PRESENT_FRAG_SPV}" "-DHDR=${PRESENT_FRAG_HDR}" "-DNAME=pv_blit_frag"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        DEPENDS "${SHADER_SRC_DIR}/pv_blit.vert" "${SHADER_SRC_DIR}/pv_blit.frag"
                "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        COMMENT "Compiling present blit shaders -> SPIR-V (vulkan1.1)"
        VERBATIM)

add_custom_target(present_shaders DEPENDS "${PRESENT_VERT_HDR}" "${PRESENT_FRAG_HDR}")

# Manual plane-view blit: same stages but 4 bindings (curr/prev x Y/UV) and a hand-written
# BT.709/601 narrow/full conversion, for when the driver's sampler conversion misbehaves.
set(PRESENT_FRAG_PLANES_SPV "${SHADER_GEN_DIR}/pv_blit_planes_frag.spv")
set(PRESENT_FRAG_PLANES_HDR "${SHADER_GEN_DIR}/pv_frag_planes.h")
add_custom_command(
        OUTPUT "${PRESENT_FRAG_PLANES_HDR}"
        COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.1 -S frag
                -o "${PRESENT_FRAG_PLANES_SPV}" "${SHADER_SRC_DIR}/pv_blit_planes.frag"
        COMMAND "${CMAKE_COMMAND}"
                "-DSPV=${PRESENT_FRAG_PLANES_SPV}" "-DHDR=${PRESENT_FRAG_PLANES_HDR}"
                "-DNAME=pv_blit_planes_frag"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        DEPENDS "${SHADER_SRC_DIR}/pv_blit_planes.frag"
                "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        COMMENT "Compiling present planes blit shader -> SPIR-V (vulkan1.1)"
        VERBATIM)
add_custom_target(present_planes_shaders DEPENDS "${PRESENT_FRAG_PLANES_HDR}")

# Present-cadence HUD: reads a host-written 60-entry present-kind history, drawn as a strip.
set(PRESENT_FRAG_HUD_SPV "${SHADER_GEN_DIR}/pv_hud_frag.spv")
set(PRESENT_FRAG_HUD_HDR "${SHADER_GEN_DIR}/pv_hud.h")
add_custom_command(
        OUTPUT "${PRESENT_FRAG_HUD_HDR}"
        COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.1 -S frag
                -o "${PRESENT_FRAG_HUD_SPV}" "${SHADER_SRC_DIR}/pv_hud.frag"
        COMMAND "${CMAKE_COMMAND}"
                "-DSPV=${PRESENT_FRAG_HUD_SPV}" "-DHDR=${PRESENT_FRAG_HUD_HDR}"
                "-DNAME=pv_hud_frag"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        DEPENDS "${SHADER_SRC_DIR}/pv_hud.frag"
                "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        COMMENT "Compiling present HUD shader -> SPIR-V (vulkan1.1)"
        VERBATIM)
add_custom_target(present_hud_shaders DEPENDS "${PRESENT_FRAG_HUD_HDR}")
add_dependencies(chiaki-jni present_shaders)
add_dependencies(chiaki-jni present_planes_shaders)
add_dependencies(chiaki-jni present_hud_shaders)
add_dependencies(chiaki-jni framegen_shaders)
