cmake_minimum_required(VERSION 3.16)
project(cavity_occa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OCCA REQUIRED)
find_package(OpenMP)

get_filename_component(CAVITY_OKL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/okl" ABSOLUTE)

add_executable(cavity_occa cavity_occa.cpp)
target_compile_definitions(cavity_occa PRIVATE CAVITY_OKL_DIR="${CAVITY_OKL_DIR}")
target_link_libraries(cavity_occa PRIVATE OCCA::libocca)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cavity_occa PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(cavity_mms cavity_mms.cpp)
target_compile_definitions(cavity_mms PRIVATE CAVITY_OKL_DIR="${CAVITY_OKL_DIR}")
target_link_libraries(cavity_mms PRIVATE OCCA::libocca)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cavity_mms PRIVATE OpenMP::OpenMP_CXX)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cavity_occa PRIVATE -Wall -Wextra -O3)
    target_compile_options(cavity_mms  PRIVATE -Wall -Wextra -O3)
endif()
