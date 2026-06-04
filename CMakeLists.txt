cmake_minimum_required(VERSION 3.20)
project(cpp_autograd_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── pybind11 ──────────────────────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG        v2.11.1 # Or the latest stable 2.x release
)
FetchContent_MakeAvailable(pybind11)
# ── core engine library ───────────────────────────────────────────────────────
# compiled as a static lib so both the python module and the test binary
# link against the same object code without recompiling

add_library(autograd_core STATIC
    src/Tensor.cpp
    src/Ops.cpp
)

target_include_directories(autograd_core PUBLIC include)

# Cross-platform compiler warning flags
if(MSVC)
    # MSVC warning level 4 (equivalent to -Wall -Wextra)
    add_compile_options(/W4)
    # If you had -Werror, uncomment the next line to treat warnings as errors in MSVC:
    # add_compile_options(/WX)
else()
    # GNU/Clang flags
    add_compile_options(-Wall -Wextra)
    # add_compile_options(-Werror)
endif()

# ── python extension module ───────────────────────────────────────────────────

pybind11_add_module(autograd src/Bindings.cpp)
target_link_libraries(autograd PRIVATE autograd_core)
target_include_directories(autograd PRIVATE include)

# ── test binary ───────────────────────────────────────────────────────────────

add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE autograd_core)
target_include_directories(test_engine PRIVATE include)

if(MSVC)
    target_compile_options(test_engine PRIVATE /W4)
else()
    target_compile_options(test_engine PRIVATE -Wall -Wextra)
endif()