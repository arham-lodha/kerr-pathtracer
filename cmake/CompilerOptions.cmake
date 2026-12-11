# Project-wide compiler settings, applied through an INTERFACE target so that
# third-party code fetched with FetchContent is not affected.
#
# Floating-point policy (see PLAN.md §8.4): results must be reproducible across
# arm64 (M1) and x86-64 (Windows laptop, NEMO). So:
#   * no automatic FMA contraction   (-ffp-contract=off, MSVC /fp:precise)
#   * no -ffast-math / /fp:fast      (also enforced in src/bh/config.hpp)

add_library(bh_options INTERFACE)
add_library(bh::options ALIAS bh_options)

if(MSVC)
    target_compile_options(bh_options INTERFACE
        /W4
        /permissive-
        /utf-8
        /Zc:__cplusplus
        /fp:precise          # MSVC 2022 only contracts with /fp:contract
    )
    target_compile_definitions(bh_options INTERFACE
        _USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS)
    if(BH_WARNINGS_AS_ERRORS)
        target_compile_options(bh_options INTERFACE /WX)
    endif()
else()
    target_compile_options(bh_options INTERFACE
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wnon-virtual-dtor
        -Wold-style-cast
        -Wcast-align
        -Woverloaded-virtual
        -Wnull-dereference
        -Wdouble-promotion   # catches accidental float -> double mixing
        -Wformat=2
        -Wimplicit-fallthrough
        -ffp-contract=off
        -fno-fast-math
    )
    if(BH_WARNINGS_AS_ERRORS)
        target_compile_options(bh_options INTERFACE -Werror)
    endif()
    if(BH_ENABLE_SANITIZERS)
        target_compile_options(bh_options INTERFACE
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(bh_options INTERFACE -fsanitize=address,undefined)
    endif()
endif()
