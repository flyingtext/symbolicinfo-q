# Compose independently selectable build Commands. Runtime numeric policies
# live on Carrier; these commands run before targets are created.
include("${CMAKE_CURRENT_LIST_DIR}/../src/common/optimization/ipo/configure.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../src/common/optimization/native-build/configure.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../src/common/optimization/pgo/configure.cmake")
# Never enable fast-math, precision narrowing, or FMA reassociation here.

include("${CMAKE_CURRENT_LIST_DIR}/../src/common/optimization/packed-fma/configure.cmake")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-ffp-contract=off)
endif()
