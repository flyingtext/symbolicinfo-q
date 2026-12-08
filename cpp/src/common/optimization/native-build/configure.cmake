# Build-time Command: Deferred / Contraction. OFF keeps portable target flags.
option(CARRIER_NATIVE "Tune instruction selection for the build machine" OFF)
if(CARRIER_NATIVE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-march=native)
    else()
        message(FATAL_ERROR "CARRIER_NATIVE requires GCC or Clang")
    endif()
endif()
