set(CARRIER_RUN_CMAKE_DIR "${CMAKE_CURRENT_LIST_DIR}")
function(carrier_qasm_build_info target)
    set(info_dir "${CMAKE_CURRENT_BINARY_DIR}/qasm-build-info")
    add_custom_target(${target}_build_info
        COMMAND "${CMAKE_COMMAND}"
            "-DCARRIER_ROOT=${CARRIER_RUN_CMAKE_DIR}/.."
            "-DCARRIER_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DCARRIER_OUTPUT=${info_dir}/carrier_qasm_build_info.hpp"
            -P "${CARRIER_RUN_CMAKE_DIR}/CarrierRunBuildInfo.cmake"
        BYPRODUCTS "${info_dir}/carrier_qasm_build_info.hpp"
        VERBATIM)
    add_dependencies(${target} ${target}_build_info)
    target_include_directories(${target} PRIVATE "${info_dir}")
    target_compile_definitions(${target} PRIVATE
        CARRIER_BUILD_CONFIG="$<CONFIG>"
        CARRIER_BUILD_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
endfunction()
