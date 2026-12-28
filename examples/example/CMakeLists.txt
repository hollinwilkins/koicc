# example: Koi's scenes in a GLFW window on any backend, or headless into
# PNGs (see main.c). Built with koicc as the C compiler:
#
#   cmake -S examples/example -B build-example -DCMAKE_C_COMPILER=koicc
#   cmake --build build-example
#   build-example/example cube
#
# Uses an installed GLFW 3 (find_package), else fetches GLFW 3.4.
cmake_minimum_required(VERSION 3.20)
project(example C)
if(APPLE)
  enable_language(OBJC)
endif()

find_package(glfw3 3.3 CONFIG QUIET)
if(NOT glfw3_FOUND)
  include(FetchContent)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(glfw)
endif()
find_package(Threads REQUIRED)

add_executable(example main.c present.c scenes.c)
if(APPLE)
  target_sources(example PRIVATE present_metal.m)
  target_link_libraries(example PRIVATE "-framework Cocoa" "-framework Metal" "-framework QuartzCore")
endif()
target_link_libraries(example PRIVATE glfw Threads::Threads m ${CMAKE_DL_LIBS})
