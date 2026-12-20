cmake_minimum_required(VERSION 4.4)
project(fluidsim CUDA)

set(CMAKE_CUDA_STANDARD 20)

set(PROJECT_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/fluidsim.cu)

set(IMGUI_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/imgui.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/imgui_draw.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/imgui_tables.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/imgui_widgets.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/backends/imgui_impl_sdl3.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui/backends/imgui_impl_opengl3.cpp)

add_subdirectory(deps/glad)
add_subdirectory(deps/SDL)

add_executable(fluidsim ${PROJECT_SOURCES} ${IMGUI_SOURCES})
target_include_directories(fluidsim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps/imgui)
target_link_libraries(fluidsim PRIVATE SDL3::SDL3 glad::glad)
set_target_properties(fluidsim PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
if(MSVC)
    target_compile_options(fluidsim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    target_compile_options(fluidsim PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>)
endif()