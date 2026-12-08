include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(WEBGPU_BACKEND WGPU CACHE STRING "WebGPU implementation")
set(WEBGPU_LINK_TYPE SHARED CACHE STRING "WebGPU linkage")
if(NOT WEBGPU_BACKEND STREQUAL "WGPU")
    message(FATAL_ERROR "Carrier currently uses wgpu-native polling; WEBGPU_BACKEND must be WGPU")
endif()
FetchContent_Declare(webgpu_distribution
  URL https://codeload.github.com/eliemichel/WebGPU-distribution/tar.gz/17dcd42a7683355e7a40ac4e97e77f36dff5b5ab
  URL_HASH SHA256=e20d22d276b2be22938601a89992b32f2694cc03b6148af5618b2d256c715522)
FetchContent_MakeAvailable(webgpu_distribution)
