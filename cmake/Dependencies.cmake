# Third-party dependencies. Everything is fetched at configure time and pinned,
# so a fresh clone builds the same way on every machine.
include(FetchContent)

# --- stb (single-header image writer) ---------------------------------------
FetchContent_Declare(stb
    URL      https://github.com/nothings/stb/archive/6b5799bae8a1fe3792691ef4b72ae26434c3e799.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(stb)
add_library(stb_headers INTERFACE)
# SYSTEM: don't show warnings from third-party headers.
target_include_directories(stb_headers SYSTEM INTERFACE ${stb_SOURCE_DIR})
add_library(stb::stb ALIAS stb_headers)

# --- doctest ------------------------------------------------------------------
if(BH_BUILD_TESTS)
    FetchContent_Declare(doctest
        URL      https://github.com/doctest/doctest/archive/refs/tags/v2.5.3.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(doctest)
    list(APPEND CMAKE_MODULE_PATH ${doctest_SOURCE_DIR}/scripts/cmake)
endif()

# --- Embree (optional, OFF by default) --------------------------------------
# Not fetched: install it yourself (brew install embree / vcpkg / Intel
# installer) and configure with -DBH_USE_EMBREE=ON. A plain fallback BVH must
# always exist so the build works without it.
if(BH_USE_EMBREE)
    find_package(embree 4 REQUIRED)
    message(STATUS "Embree ${embree_VERSION} found")
endif()

# --- Threads ------------------------------------------------------------------
find_package(Threads REQUIRED)
