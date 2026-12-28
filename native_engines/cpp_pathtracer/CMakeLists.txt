cmake_minimum_required(VERSION 3.20)
project(teleion_cpp23_pathtracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(teleion_pathtracer teleion_pathtracer.cpp)
target_compile_options(teleion_pathtracer PRIVATE -O3 -ffast-math -Wall -Wextra -Wno-unused-parameter)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
  target_compile_options(teleion_pathtracer PRIVATE -mcpu=apple-m2)
endif()

find_package(Threads REQUIRED)
target_link_libraries(teleion_pathtracer PRIVATE Threads::Threads)
