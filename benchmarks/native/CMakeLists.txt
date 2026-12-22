cmake_minimum_required(VERSION 3.20)
project(arcspot_llama_bench LANGUAGES C CXX)

# The llama.cpp C API changes between releases, so the benchmark is pinned to
# one tag and the commit behind it is checked after download.
set(ARCSPOT_LLAMA_CPP_TAG "v1.2.0")
set(ARCSPOT_LLAMA_CPP_COMMIT "7b923e60af99239b876f33c192b736623ab573cf")
set(ARCSPOT_LLAMA_CPP_DIR "" CACHE PATH "Existing llama.cpp checkout to use instead of downloading one")
option(ARCSPOT_BUILD_TESTS "Build the unit tests and the smoke test" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Static libraries keep the result a single executable, with no DLL search
# path to configure on Windows.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries")
foreach(component COMMON TESTS TOOLS EXAMPLES SERVER APP)
    set(LLAMA_BUILD_${component} OFF CACHE BOOL "" FORCE)
endforeach()

if(ARCSPOT_LLAMA_CPP_DIR)
    set(llama_source "${ARCSPOT_LLAMA_CPP_DIR}")
    add_subdirectory("${llama_source}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    # Some llama.cpp paths exceed the 260 characters Windows allows by default.
    FetchContent_Declare(llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG ${ARCSPOT_LLAMA_CPP_TAG}
        GIT_SHALLOW TRUE
        GIT_CONFIG core.longpaths=true
        GIT_PROGRESS TRUE)
    FetchContent_MakeAvailable(llama_cpp)
    set(llama_source "${llama_cpp_SOURCE_DIR}")
endif()

find_package(Git REQUIRED)
execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
    WORKING_DIRECTORY "${llama_source}"
    OUTPUT_VARIABLE llama_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT llama_commit STREQUAL ARCSPOT_LLAMA_CPP_COMMIT)
    if(ARCSPOT_LLAMA_CPP_DIR)
        message(WARNING "llama.cpp is at ${llama_commit}; tested with ${ARCSPOT_LLAMA_CPP_COMMIT}")
    else()
        message(FATAL_ERROR "llama.cpp ${ARCSPOT_LLAMA_CPP_TAG} resolved to ${llama_commit}, expected ${ARCSPOT_LLAMA_CPP_COMMIT}")
    endif()
endif()

find_package(Threads REQUIRED)

add_library(arcspot_bench_core STATIC
    src/memory.cpp
    src/options.cpp
    src/report.cpp
    src/runner.cpp)
target_include_directories(arcspot_bench_core PUBLIC src)
target_compile_features(arcspot_bench_core PUBLIC cxx_std_17)
target_compile_definitions(arcspot_bench_core PRIVATE
    ARCSPOT_LLAMA_COMMIT="${llama_commit}"
    ARCSPOT_BUILD_TYPE="$<CONFIG>")
target_link_libraries(arcspot_bench_core PUBLIC llama ggml Threads::Threads)
if(WIN32)
    target_compile_definitions(arcspot_bench_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(arcspot_bench_core PRIVATE psapi)
endif()

add_executable(arcspot-llama-bench src/main.cpp)
target_link_libraries(arcspot-llama-bench PRIVATE arcspot_bench_core)

set(own_targets arcspot_bench_core arcspot-llama-bench)

if(ARCSPOT_BUILD_TESTS)
    enable_testing()

    add_executable(unit-tests tests/unit_tests.cpp)
    target_link_libraries(unit-tests PRIVATE arcspot_bench_core)
    add_test(NAME unit COMMAND unit-tests)

    # The smoke test runs the real benchmark on a random-weight model that is
    # generated on the spot, so it needs neither a download nor a GPU.
    add_executable(make-tiny-model tests/make_tiny_model.cpp)
    target_link_libraries(make-tiny-model PRIVATE ggml)
    target_compile_features(make-tiny-model PRIVATE cxx_std_17)
    list(APPEND own_targets unit-tests make-tiny-model)

    set(tiny_model "${CMAKE_BINARY_DIR}/tiny-random.gguf")
    add_test(NAME make_tiny_model COMMAND make-tiny-model "${tiny_model}")
    set_tests_properties(make_tiny_model PROPERTIES FIXTURES_SETUP tiny_model)

    add_test(NAME smoke COMMAND arcspot-llama-bench
        --model "${tiny_model}" --prompt-tokens 8,40 --gen-tokens 4 --parallel 1,3
        --ubatch 16 --kv-type f16,q8_0 --threads 2 --repetitions 2
        --output "${CMAKE_BINARY_DIR}/smoke.json")
    set_tests_properties(smoke PROPERTIES FIXTURES_REQUIRED tiny_model TIMEOUT 120)

    add_test(NAME missing_model COMMAND arcspot-llama-bench --model does-not-exist.gguf)
    set_tests_properties(missing_model PROPERTIES WILL_FAIL TRUE)
endif()

foreach(target IN LISTS own_targets)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
