cmake_minimum_required(VERSION 4.4)
project(glad C)

set(CMAKE_C_STANDARD 17)

add_library(glad STATIC glad.c)
add_library(glad::glad ALIAS glad)
target_include_directories(glad PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
