# All unit tests compile into one executable. To add tests, create a new
# test_*.cpp file here and add it to the list below.
add_executable(bh_tests
    test_main.cpp
    test_sanity.cpp
    test_image.cpp
    test_spacetime_interface.cpp
)
target_link_libraries(bh_tests PRIVATE bh::core doctest::doctest)

# Register each TEST_CASE with CTest individually.
include(doctest)
doctest_discover_tests(bh_tests WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
