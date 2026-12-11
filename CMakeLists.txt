cmake_minimum_required(VERSION 3.24)

project(BlackHole
    VERSION 0.1.0
    DESCRIPTION "Kerr black hole path tracer"
    LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(BH_BUILD_TESTS          "Build unit tests (doctest)"                 ON)
option(BH_BUILD_APPS           "Build executables in apps/"                 ON)
option(BH_WARNINGS_AS_ERRORS   "Treat compiler warnings as errors"          OFF)
option(BH_USE_EMBREE           "Use Intel Embree for BVH (optional)"        OFF)
option(BH_ENABLE_SANITIZERS    "Enable ASan + UBSan (GCC/Clang, non-MSVC)"  OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)
include(Dependencies)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_subdirectory(src)

if(BH_BUILD_APPS)
    add_subdirectory(apps)
endif()

if(BH_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
