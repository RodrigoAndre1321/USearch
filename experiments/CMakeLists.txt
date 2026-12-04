
cmake_minimum_required(VERSION 3.20)

project(usearch_abs_experiments LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(
    benchmark_independiente
    benchmark_independiente.cpp
)

target_include_directories(
    benchmark_independiente
    PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
)
target_compile_definitions(
    benchmark_independiente
    PRIVATE IMPLEMENTACION=0
)