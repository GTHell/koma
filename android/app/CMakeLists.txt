
cmake_minimum_required(VERSION 3.2)

set(CMAKE_CXX_STANDARD 14)

# --- RIFE neural frame generation (method 3) ---------------------------------------------
# ncnn was cross-built for arm64 with NCNN_VULKAN=ON into libncnn.a. RIFE compiles as part of
# chiaki-jni rather than a separate .so, because it is only ever called from the video path.
set(NCNN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../ncnn")
set(RIFE_SRC_DIR src/main/cpp/rife)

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
        src/main/cpp/rife-jni.cpp
        ${RIFE_SRC_DIR}/rife.cpp
        ${RIFE_SRC_DIR}/warp.cpp)

target_link_libraries(chiaki-jni chiaki-lib)

# RIFE is C++14 with exceptions and RTTI; chiaki-jni is C. Keep them per-target.
set_target_properties(chiaki-jni PROPERTIES
        CXX_STANDARD 14
        CXX_STANDARD_REQUIRED ON)
target_compile_options(chiaki-jni PRIVATE -frtti -fexceptions -O3 -DNDEBUG)

# RIFE resolves the hex-embedded shaders locally; ncnn headers come from the real tree.
target_include_directories(chiaki-jni PRIVATE ${RIFE_SRC_DIR})
# ncnn removed Option::use_shader_pack8; warp.cpp only uses it to skip an optional pack8 path,
# so define it to 0 rather than editing the vendored file's logic.
target_compile_definitions(chiaki-jni PRIVATE NCNN_COMPAT_NO_SHADER_PACK8=1)

# --- ncnn (Vulkan) ------------------------------------------------------------------------
# libncnn.a is arm64-v8a only, so linking it into the other ABIs fails with
# "incompatible with armelf_linux_eabi". Guard the whole block by ABI.
if(ANDROID_ABI STREQUAL "arm64-v8a" AND EXISTS "${NCNN_ROOT}/build-android/src/libncnn.a")
    add_library(ncnn STATIC IMPORTED)
    set_target_properties(ncnn PROPERTIES
            IMPORTED_LOCATION "${NCNN_ROOT}/build-android/src/libncnn.a"
            INTERFACE_INCLUDE_DIRECTORIES
                "${NCNN_ROOT}/src;${NCNN_ROOT}/build-android/src")
    target_include_directories(chiaki-jni PRIVATE
        "${NCNN_ROOT}/src"          # net.h, mat.h, layer.h ...
        "${NCNN_ROOT}/build-android/src")   # ncnn_export.h, layer_registry.h, platform.h
    target_link_libraries(chiaki-jni ncnn)
    find_library(ANDROID_LIB_VULKAN vulkan)
    if(ANDROID_LIB_VULKAN)
        target_link_libraries(chiaki-jni "${ANDROID_LIB_VULKAN}")
    endif()
    find_library(ANDROID_LIB_OPENMP omp)
    if(ANDROID_LIB_OPENMP)
        target_link_libraries(chiaki-jni "${ANDROID_LIB_OPENMP}")
    endif()
    target_compile_definitions(chiaki-jni PRIVATE NCNN_VULKAN=1 NCNN_SIMPLEVK=1)

    # libncnn.a with Vulkan also needs the glslang + SPIR-V archives it was built against, and
    # Android has no system OpenMP: libomp ships inside the NDK only for clang's runtime, so
    # ncnn's OpenMP-annotated kernels need -static-openmp resolved at link time.
    set(NCNN_BUILD "${NCNN_ROOT}/build-android")
    foreach(extra
            "${NCNN_BUILD}/glslang/glslang/libglslang.a"
            "${NCNN_BUILD}/glslang/glslang/libMachineIndependent.a"
            "${NCNN_BUILD}/glslang/glslang/libGenericCodeGen.a"
            "${NCNN_BUILD}/glslang/glslang/libglslang-default-resource-limits.a"
            "${NCNN_BUILD}/glslang/glslang/OSDependent/Unix/libOSDependent.a"
            "${NCNN_BUILD}/glslang/SPIRV/libSPIRV.a")
        if(EXISTS "${extra}")
            target_link_libraries(chiaki-jni "${extra}")
        else()
            message(WARNING "RIFE: missing ${extra}")
        endif()
    endforeach()

    # clang's OpenMP runtime, shipped with the NDK. Link the STATIC archive and point the linker
    # at the exact directory: -static-openmp alone still emitted a DT_NEEDED on libomp.so, which
    # is not packaged into the APK, so the app died with
    #   UnsatisfiedLinkError: dlopen failed: library "libomp.so" not found
    set(NDK_OMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../android-sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/19/lib/linux/aarch64")
    if(EXISTS "${NDK_OMP_DIR}/libomp.a")
        target_link_libraries(chiaki-jni "${NDK_OMP_DIR}/libomp.a")
        message(STATUS "RIFE: static OpenMP ${NDK_OMP_DIR}/libomp.a")
    else()
        message(WARNING "RIFE: libomp.a not found at ${NDK_OMP_DIR}")
    endif()

    message(STATUS "RIFE: linking ncnn ${NCNN_ROOT}/build-android/src/libncnn.a")
else()
    # Other ABIs (and any build without ncnn) get the other two methods only.
    message(STATUS "RIFE: not enabled for ABI '${ANDROID_ABI}' (arm64-v8a only)")
    target_compile_definitions(chiaki-jni PRIVATE CHIAKI_WITHOUT_RIFE=1)
endif()

find_library(ANDROID_LIB_LOG log)
find_library(ANDROID_LIB_MEDIANDK mediandk)
find_library(ANDROID_LIB_ANDROID android)
target_link_libraries(chiaki-jni "${ANDROID_LIB_LOG}" "${ANDROID_LIB_MEDIANDK}" "${ANDROID_LIB_ANDROID}")

find_package (oboe REQUIRED CONFIG)
target_link_libraries(chiaki-jni oboe::oboe)
