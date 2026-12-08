cmake_minimum_required(VERSION 3.20)
project(indic_tiny_tts LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -pthread")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/onnxruntime
)

link_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

# Common library for TTS engine
add_library(tts_engine STATIC
    src/tts_engine.cpp
    src/text_normalizer.cpp
    src/telugu_frontend.cpp
)

# Link ONNX Runtime to the engine
target_link_libraries(tts_engine
    onnxruntime
    pthread
)

# Executable: HTTP Server
# Redis audio cache (hiredis + OpenSSL SHA-256); only the server uses it.
find_package(OpenSSL REQUIRED)
find_library(HIREDIS_LIB hiredis REQUIRED)
add_executable(tts_server
    src/main.cpp
    src/audio_cache.cpp
)
target_link_libraries(tts_server
    tts_engine
    onnxruntime
    ${HIREDIS_LIB}
    OpenSSL::Crypto
    pthread
)
set_target_properties(tts_server PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib:${CMAKE_CURRENT_SOURCE_DIR}/lib"
)

# Executable: CLI Tool
add_executable(tts_cli
    src/cli.cpp
)
target_link_libraries(tts_cli
    tts_engine
    onnxruntime
    pthread
)
set_target_properties(tts_cli PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib:${CMAKE_CURRENT_SOURCE_DIR}/lib"
)

# Executable: Benchmark Suite
add_executable(bench_cpp
    src/bench.cpp
)
target_link_libraries(bench_cpp
    tts_engine
    onnxruntime
    pthread
)
set_target_properties(bench_cpp PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib:${CMAKE_CURRENT_SOURCE_DIR}/lib"
)
