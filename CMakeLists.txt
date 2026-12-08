cmake_minimum_required(VERSION 3.21)

set(CMAKE_POLICY_DEFAULT_CMP0194 NEW)

project(qwen3_asr_cpp VERSION 0.1.0 LANGUAGES C CXX)

if(MSVC AND CMAKE_CXX_COMPILER)
    set(
        CMAKE_ASM_COMPILER
        "${CMAKE_CXX_COMPILER}"
        CACHE FILEPATH
        "MSVC-compatible assembler compiler"
        FORCE
    )
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

if(UNIX AND NOT APPLE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    set(CMAKE_BUILD_RPATH "$ORIGIN")
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

set(
    QWEN3ASR_MODEL_DIR
    "${PROJECT_SOURCE_DIR}/models"
    CACHE PATH
    "Directory containing Qwen3-ASR runtime models"
)
set(
    QWEN3ASR_TEST_DATA_DIR
    "${PROJECT_SOURCE_DIR}/testdata"
    CACHE PATH
    "Directory containing golden test fixtures"
)
set(
    QWEN3ASR_VCPKG_ROOT
    ""
    CACHE PATH
    "vcpkg root; auto-detected when empty"
)

set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries")

if(BUILD_SHARED_LIBS)
    set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
else()
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
endif()

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)

option(
    QWEN3ASR_ENABLE_CUDA
    "Build Qwen3-ASR with the GGML CUDA backend"
    OFF
)
option(
    QWEN3ASR_ENABLE_E2E_REGRESSION
    "Register the long end-to-end ASR regression with CTest"
    OFF
)
set(
    QWEN3ASR_CUDA_ARCHITECTURES
    "native"
    CACHE STRING
    "CUDA architectures: native or a semicolon-separated list"
)

if(QWEN3ASR_ENABLE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
    set(
        CMAKE_CUDA_ARCHITECTURES
        "${QWEN3ASR_CUDA_ARCHITECTURES}"
        CACHE STRING "" FORCE
    )
    message(STATUS "Qwen3-ASR CUDA backend enabled")
    message(
        STATUS
        "Qwen3-ASR CUDA architectures: ${QWEN3ASR_CUDA_ARCHITECTURES}"
    )
else()
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
    message(STATUS "Qwen3-ASR CUDA backend disabled")
endif()

if(POLICY CMP0194)
    cmake_policy(SET CMP0194 NEW)
endif()

set(QWEN3ASR_GGML_VENDOR_DIR "${PROJECT_SOURCE_DIR}/vendor/ggml-0.29.0")
if(NOT EXISTS "${QWEN3ASR_GGML_VENDOR_DIR}")
    set(
        QWEN3ASR_GGML_ARCHIVE
        "${PROJECT_SOURCE_DIR}/vendor/ggml-0.29.0.tar.gz"
    )
    if(NOT EXISTS "${QWEN3ASR_GGML_ARCHIVE}")
        message(FATAL_ERROR "Missing vendor archive: ${QWEN3ASR_GGML_ARCHIVE}")
    endif()
    message(STATUS "Extracting ggml-0.29.0.tar.gz")
    file(
        ARCHIVE_EXTRACT
        INPUT "${QWEN3ASR_GGML_ARCHIVE}"
        DESTINATION "${PROJECT_SOURCE_DIR}/vendor"
    )
endif()

add_subdirectory(vendor/ggml-0.29.0)

if(NOT DEFINED VCPKG_TARGET_TRIPLET)
    if(WIN32)
        set(qwen3_asr_vcpkg_triplet "x64-windows")
    elseif(APPLE)
        set(qwen3_asr_vcpkg_triplet "x64-osx")
    else()
        set(qwen3_asr_vcpkg_triplet "x64-linux")
    endif()

    if(QWEN3ASR_VCPKG_ROOT AND
       NOT EXISTS
           "${QWEN3ASR_VCPKG_ROOT}/installed/${qwen3_asr_vcpkg_triplet}/share/ffmpeg")
        set(QWEN3ASR_VCPKG_ROOT "" CACHE PATH "" FORCE)
    endif()
    if(NOT QWEN3ASR_VCPKG_ROOT)
        foreach(vcpkg_candidate
                "$ENV{VCPKG_ROOT}"
                "D:/Tools/vcpkg"
                "C:/vcpkg"
                "$ENV{USERPROFILE}/vcpkg"
                "$ENV{HOME}/vcpkg")
            if(vcpkg_candidate AND
               EXISTS "${vcpkg_candidate}/scripts/buildsystems/vcpkg.cmake" AND
               EXISTS
                   "${vcpkg_candidate}/installed/${qwen3_asr_vcpkg_triplet}/share/ffmpeg")
                set(QWEN3ASR_VCPKG_ROOT "${vcpkg_candidate}" CACHE PATH "" FORCE)
                break()
            endif()
        endforeach()
    endif()

    if(QWEN3ASR_VCPKG_ROOT)
        set(
            vcpkg_installed_dir
            "${QWEN3ASR_VCPKG_ROOT}/installed/${qwen3_asr_vcpkg_triplet}"
        )
        list(PREPEND CMAKE_PREFIX_PATH "${vcpkg_installed_dir}")
        list(PREPEND CMAKE_LIBRARY_PATH "${vcpkg_installed_dir}/lib")
        list(PREPEND CMAKE_INCLUDE_PATH "${vcpkg_installed_dir}/include")
        list(PREPEND CMAKE_MODULE_PATH "${vcpkg_installed_dir}/share/ffmpeg")
        set(QWEN3ASR_MANUAL_VCPKG_APPLOCAL ON)
        if(WIN32)
            file(
                GLOB QWEN3ASR_VCPKG_RUNTIME_DLLS
                "${vcpkg_installed_dir}/bin/avcodec*.dll"
                "${vcpkg_installed_dir}/bin/avformat*.dll"
                "${vcpkg_installed_dir}/bin/avutil*.dll"
                "${vcpkg_installed_dir}/bin/swresample*.dll"
            )
        endif()
    endif()
endif()

find_package(FFMPEG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(uni-algo CONFIG REQUIRED)

function(qwen3_asr_copy_vcpkg_runtime target)
    if(NOT QWEN3ASR_MANUAL_VCPKG_APPLOCAL OR
       NOT QWEN3ASR_VCPKG_RUNTIME_DLLS)
        return()
    endif()
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "EXECUTABLE" OR
       target_type STREQUAL "SHARED_LIBRARY")
        add_custom_command(
            TARGET ${target}
            POST_BUILD
            COMMAND
                "${CMAKE_COMMAND}" -E copy_if_different
                ${QWEN3ASR_VCPKG_RUNTIME_DLLS}
                "$<TARGET_FILE_DIR:${target}>"
            VERBATIM
        )
    endif()
endfunction()

function(qwen3_asr_configure_target target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_include_directories(
        ${target}
        PUBLIC
            "${PROJECT_SOURCE_DIR}/src"
    )
    target_compile_definitions(
        ${target}
        PRIVATE
            UNI_ALGO_STATIC_DATA
    )
    if(MSVC)
        target_compile_options(
            ${target}
            PRIVATE
                /W4
                /permissive-
                /utf-8
        )
    else()
        target_compile_options(
            ${target}
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
        )
    endif()
    target_link_libraries(
        ${target}
        PRIVATE
            nlohmann_json::nlohmann_json
            uni-algo::uni-algo
    )
    qwen3_asr_copy_vcpkg_runtime(${target})
    if(UNIX AND FFMPEG_LIBRARY_DIRS)
        set_property(
            TARGET ${target}
            APPEND
            PROPERTY BUILD_RPATH ${FFMPEG_LIBRARY_DIRS}
        )
    endif()
endfunction()

add_library(
    qwen3_asr_audio
    STATIC
    "${PROJECT_SOURCE_DIR}/src/audio_frontend.cpp"
)
qwen3_asr_configure_target(qwen3_asr_audio)
target_include_directories(
    qwen3_asr_audio
    SYSTEM PRIVATE
        ${FFMPEG_INCLUDE_DIRS}
)
target_link_libraries(
    qwen3_asr_audio
    PUBLIC
        ${FFMPEG_libavformat_LIBRARY}
        ${FFMPEG_libavcodec_LIBRARY}
        ${FFMPEG_libavutil_LIBRARY}
        ${FFMPEG_libswresample_LIBRARY}
)

add_library(
    qwen3_asr_text
    STATIC
    "${PROJECT_SOURCE_DIR}/src/prompt_builder.cpp"
    "${PROJECT_SOURCE_DIR}/src/text_tokenizer.cpp"
)
qwen3_asr_configure_target(qwen3_asr_text)

add_library(
    qwen3_asr_model
    STATIC
    "${PROJECT_SOURCE_DIR}/src/gguf_model.cpp"
)
qwen3_asr_configure_target(qwen3_asr_model)
target_link_libraries(
    qwen3_asr_model
    PUBLIC
        ggml
        qwen3_asr_audio
        qwen3_asr_text
)

add_library(
    qwen3_asr_core
    STATIC
    "${PROJECT_SOURCE_DIR}/src/aut_encoder.cpp"
    "${PROJECT_SOURCE_DIR}/src/ggml_session.cpp"
    "${PROJECT_SOURCE_DIR}/src/qwen3_asr.cpp"
    "${PROJECT_SOURCE_DIR}/src/qwen3_lm.cpp"
    "${PROJECT_SOURCE_DIR}/src/sampler.cpp"
)
qwen3_asr_configure_target(qwen3_asr_core)
target_link_libraries(
    qwen3_asr_core
    PUBLIC
        ggml
        qwen3_asr_audio
        qwen3_asr_text
        qwen3_asr_model
)
set_target_properties(
    qwen3_asr_core
    PROPERTIES
        OUTPUT_NAME qwen3_asr
)

add_executable(
    qwen3asr-cli
    "${PROJECT_SOURCE_DIR}/app/qwen3asr_cli.cpp"
)
qwen3_asr_configure_target(qwen3asr-cli)
target_link_libraries(qwen3asr-cli PRIVATE qwen3_asr_core)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
