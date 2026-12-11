# Core library. Add new .cpp files to the list below as you write them
# (e.g. bh/spacetime/kerr.cpp, bh/integrator/dormand_prince.cpp).
add_library(bh_core STATIC
    bh/image/image.cpp
    bh/image/image_io.cpp
)
add_library(bh::core ALIAS bh_core)

target_include_directories(bh_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bh_core
    PUBLIC  bh::options Threads::Threads
    PRIVATE bh_stb_impl)

if(BH_USE_EMBREE)
    target_link_libraries(bh_core PUBLIC embree)
    target_compile_definitions(bh_core PUBLIC BH_HAS_EMBREE=1)
endif()

# stb's implementation lives in its own target so our strict warnings
# don't apply to third-party code.
add_library(bh_stb_impl STATIC third_party/stb_impl.cpp)
target_link_libraries(bh_stb_impl PUBLIC stb::stb)
