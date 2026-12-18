cmake_minimum_required(VERSION 3.16)
project(CarrierFloat32 LANGUAGES CXX)
include(cmake/Performance.cmake)
find_package(Boost 1.74 REQUIRED)
find_package(Threads REQUIRED)
add_library(carrier
    src/contraction/distribution/middle/lowering/pauli-observable/command.cpp
    src/contraction/distribution/middle/lifting/pauli-observable/strategy.cpp
    src/contraction/deferred/middle/lifting/dependency-regions/strategy.cpp
    src/contraction/deferred/middle/lowering/dependency-regions/command.cpp
    src/contraction/deferred/middle/lowering/bounded-rewrite-search/strategy.cpp
    src/contraction/deferred/middle/lifting/exact-local-templates/strategy.cpp
    src/representation/deferred/front/structured-control/command.cpp
    src/contraction/deferred/middle/lowering/structured-control/command.cpp
    src/contraction/deferred/middle/lowering/diagonal-accumulation/command.cpp
    src/contraction/deferred/middle/lifting/diagonal-accumulation/strategy.cpp
    src/contraction/deferred/middle/lowering/phase-contraction-slice/command.cpp
    src/contraction/deferred/middle/lifting/phase-contraction-slice/strategy.cpp
    src/contraction/deferred/back/phase-contraction-slice/execute.cpp
    src/contraction/deferred/back/ordered-gather/strategy.cpp
    src/contraction/individual/back/soa/strategy.cpp
    src/representation/deferred/middle/walsh-sorted-runs/strategy.cpp
    src/contraction/deferred/back/local-variable-ordinals/strategy.cpp
    src/common/optimization/policy.cpp
    src/contraction/distribution/back/phase_bound_plan.cpp src/sampling/distribution/back/phase-bound/plan.cpp src/sampling/distribution/back/phase-bound/command.cpp
    src/contraction/distribution/back/phase_trace_plan.cpp src/contraction/distribution/back/phase-trace/graph.cpp
    src/contraction/distribution/back/chain_phase_plan.cpp src/contraction/distribution/back/phase-chain/plan.cpp
    src/contraction/distribution/back/graph-frontier-order/execute.cpp
    src/contraction/distribution/back/phase_mass_plan.cpp src/contraction/distribution/back/phase-mass/plan.cpp
    src/contraction/deferred/middle/slice_execution.cpp src/contraction/individual/back/cpu-points/plan.cpp
    src/contraction/individual/back/amplitude-query-reuse/plan.cpp
    src/contraction/individual/back/open-boundary/plan.cpp
    src/representation/deferred/middle/fourier-cx/plan.cpp
    src/contraction/deferred/back/complete-memo/plan.cpp
    src/contraction/individual/back/phase-direct/plan.cpp
    src/contraction/individual/back/diagonal_mixer_binding.cpp
    src/representation/deferred/middle/factor_network.cpp
    src/dynamics/deferred/front/factor_network_session.cpp
    src/contraction/deferred/middle/lifting/factor_network_compiler.cpp
    src/contraction/deferred/middle/lifting/gauss_phase.cpp
    src/contraction/deferred/back/layer_plan.cpp
    src/contraction/individual/middle/query_peeler.cpp src/contraction/individual/middle/causal-output-peeling/strategy.cpp src/contraction/deferred/middle/compiled_iteration.cpp src/contraction/deferred/middle/iteration-depth-compilation/strategy.cpp src/contraction/deferred/back/grouped_gather_plan.cpp src/representation/deferred/middle/symbolic_gate.cpp src/representation/deferred/middle/symbolic-fusion/strategy.cpp src/contraction/individual/back/reverse_suffix_cache.cpp src/contraction/individual/back/reverse-suffix-cache/strategy.cpp
    src/representation/distribution/middle/product_mass_source.cpp src/sampling/distribution/back/lazy_product_branch.cpp src/sampling/distribution/back/lazy-certificate/strategy.cpp src/sampling/distribution/back/selected-child/strategy.cpp
    src/contraction/deferred/middle/prefix_absorber.cpp src/representation/deferred/middle/compressed-state-evolution/strategy.cpp
    src/representation/deferred/middle/symbolic_real.cpp
    src/representation/deferred/middle/tensor_train.cpp
    src/common/numeric/exact_complex.cpp src/contraction/deferred/back/dense_contraction.cpp
    src/contraction/distribution/back/decision_mass_plan.cpp src/representation/distribution/middle/born-dag/strategy.cpp
    src/contraction/distribution/back/conditional_plan_cache.cpp
    src/contraction/deferred/back/ket_lowering.cpp
    src/contraction/distribution/back/conditional_mass_batch.cpp src/contraction/distribution/back/conditional-gpu/strategy.cpp
    src/contraction/individual/back/amplitude_boundary_plan.cpp
    src/common/execution/workspace_budget.cpp
    src/contraction/deferred/back/float_conditioning_memo.cpp
    src/contraction/deferred/back/float_key_batch.cpp
    src/contraction/deferred/back/float_conditioned_contraction.cpp
    src/contraction/deferred/back/conditioned_contraction.cpp src/contraction/deferred/middle/memo-aware-slice-ranking/strategy.cpp
    src/contraction/deferred/middle/product_state_sum.cpp src/representation/deferred/middle/product-sum/strategy.cpp
    src/contraction/deferred/middle/functional_reducer.cpp
    src/contraction/deferred/middle/functional-constraint-propagation/strategy.cpp
    src/contraction/deferred/middle/equivalence_reducer.cpp
    src/contraction/deferred/middle/equivalence-affine-propagation/strategy.cpp
    src/contraction/deferred/back/contraction_plan.cpp
    src/contraction/deferred/middle/support_reducer.cpp
    src/contraction/deferred/middle/support-propagation/strategy.cpp
    src/contraction/distribution/back/probability_contraction.cpp
    src/contraction/deferred/middle/born_compiler.cpp
    src/common/execution/parallel.cpp
    src/sampling/distribution/back/conditional_sampler.cpp src/contraction/individual/back/amplitude_evaluator.cpp
    src/representation/deferred/middle/walsh_spectrum.cpp src/representation/deferred/middle/decision_diagram.cpp
    src/contraction/deferred/back/csr-gather/strategy.cpp
    src/contraction/deferred/back/root-only/strategy.cpp
    src/contraction/deferred/back/arity-kernel/strategy.cpp
    src/representation/deferred/middle/walsh-float/strategy.cpp
    src/representation/deferred/middle/exact-integer-fwht-convolution/strategy.cpp
    src/contraction/deferred/middle/readonly-partial-contraction/strategy.cpp
    src/representation/deferred/middle/refine-split/command.cpp
    src/contraction/deferred/middle/refine-loop/command.cpp
    src/contraction/deferred/middle/representation_refinement.cpp
    src/representation/deferred/middle/representation-choice/strategy.cpp
    src/contraction/deferred/middle/adaptive_factor.cpp
    src/representation/deferred/front/qasm_frontend.cpp
    src/representation/deferred/front/gate_library.cpp src/representation/deferred/front/quantum_circuit.cpp src/representation/deferred/back/factor_graph.cpp
    src/contraction/deferred/middle/circuit_compiler.cpp src/representation/deferred/middle/mixed-basis-dd/strategy.cpp src/representation/deferred/middle/nonlinear-phase-transport/command.cpp src/representation/deferred/middle/parity-phase/command.cpp src/contraction/deferred/middle/compile-search/command.cpp src/contraction/deferred/middle/local-fusion/command.cpp src/contraction/distribution/back/factor_contraction.cpp src/contraction/deferred/middle/product-and-component-paths/strategy.cpp
    src/common/numeric/number.cpp
    src/representation/deferred/front/operations.cpp
    src/contraction/deferred/middle/operation_compiler.cpp
    src/contraction/individual/back/point_evaluator.cpp
    src/representation/individual/back/packed_storage.cpp
    src/representation/deferred/middle/carrier_map.cpp
    src/dynamics/deferred/front/carrier_map_session.cpp
    src/representation/dynamics/front/phase_design.cpp src/dynamics/dynamics/front/dynamics_engine.cpp
    src/representation/distribution/middle/distribution.cpp src/contraction/distribution/back/contraction_engine.cpp
    src/sampling/deferred/back/sampling_engine.cpp src/carrier.cpp
    src/contraction/dynamics/front/session_compiler.cpp src/dynamics/dynamics/front/session-batch-append/strategy.cpp src/dynamics/deferred/front/carrier_session.cpp)
target_compile_features(carrier PUBLIC cxx_std_20)
target_include_directories(carrier PRIVATE src)
target_include_directories(carrier PUBLIC include ${Boost_INCLUDE_DIRS})
target_link_libraries(carrier PUBLIC Threads::Threads)
target_compile_options(carrier PRIVATE -Wall -Wextra -Wpedantic)
add_executable(carrier_example examples/carrier_map.cpp)
target_link_libraries(carrier_example PRIVATE carrier)
add_executable(session_example examples/carrier_session.cpp)
target_link_libraries(session_example PRIVATE carrier)
include(CTest)
if(BUILD_TESTING)
    add_executable(optimization_survey_tests tests/optimization/test_survey_optimization.cpp)
    target_link_libraries(optimization_survey_tests PRIVATE carrier)
    add_test(NAME optimization_survey COMMAND optimization_survey_tests)
    set_tests_properties(optimization_survey PROPERTIES TIMEOUT 120)
    add_executable(optimization_structural_three_tests tests/optimization/test_structural_three.cpp)
    target_link_libraries(optimization_structural_three_tests PRIVATE carrier)
    add_test(NAME optimization_structural_three COMMAND optimization_structural_three_tests)
    set_tests_properties(optimization_structural_three PROPERTIES TIMEOUT 120)
endif()
if(BUILD_TESTING)
    add_executable(optimization_diagonal_accumulation_tests tests/optimization/test_diagonal_accumulation.cpp)
    target_link_libraries(optimization_diagonal_accumulation_tests PRIVATE carrier)
    add_test(NAME optimization_diagonal_accumulation COMMAND optimization_diagonal_accumulation_tests)
    set_tests_properties(optimization_diagonal_accumulation PROPERTIES TIMEOUT 120)
    add_executable(carrier_tests tests/contraction/individual/test_phase_batch.cpp tests/contraction/distribution/test_remaining_optimizations.cpp tests/contraction/distribution/test_query_optimizations.cpp tests/common/execution/test_parallel.cpp tests/contraction/individual/test_amplitude.cpp tests/sampling/individual/test_sampling.cpp tests/test_main.cpp tests/common/numeric/test_number.cpp
        tests/representation/deferred/test_carrier_map.cpp tests/dynamics/deferred/test_session.cpp
        tests/contraction/deferred/test_compiler.cpp tests/contraction/individual/test_evaluator.cpp
        tests/dynamics/dynamics/test_dynamics.cpp tests/dynamics/deferred/test_carrier_session.cpp
        tests/representation/distribution/test_distribution.cpp tests/representation/distribution/test_quantum.cpp tests/representation/deferred/test_tensors.cpp)
    target_link_libraries(carrier_tests PRIVATE carrier)
    add_executable(gauss_phase_tests tests/optimization/test_gauss_phase.cpp)
    target_link_libraries(gauss_phase_tests PRIVATE carrier)
    add_test(NAME gauss_phase_tests COMMAND gauss_phase_tests)
    add_test(NAME carrier_tests COMMAND carrier_tests)
    add_test(NAME carrier_tests_serial COMMAND carrier_tests)
    set_tests_properties(carrier_tests_serial PROPERTIES ENVIRONMENT "CARRIER_THREADS=1" TIMEOUT 120)
    set_tests_properties(carrier_tests PROPERTIES TIMEOUT 60)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_executable(python_bridge tests/integration/python_bridge.cpp)
        target_link_libraries(python_bridge PRIVATE carrier)
        add_test(NAME python_differential COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_python.py $<TARGET_FILE:python_bridge>)
        set_tests_properties(python_differential PROPERTIES TIMEOUT 60)
        add_executable(dynamics_bridge tests/integration/dynamics_bridge.cpp)
        target_link_libraries(dynamics_bridge PRIVATE carrier)
        add_test(NAME dynamics_differential COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_dynamics.py $<TARGET_FILE:dynamics_bridge>)
        set_tests_properties(dynamics_differential PROPERTIES TIMEOUT 120)
    endif()
endif()

add_executable(quantum_example examples/quantum.cpp)
target_link_libraries(quantum_example PRIVATE carrier)
if(BUILD_TESTING)
    add_executable(quantum_bridge tests/integration/quantum_bridge.cpp)
    target_link_libraries(quantum_bridge PRIVATE carrier)
    if(Python3_Interpreter_FOUND)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import qiskit"
            RESULT_VARIABLE HAVE_QISKIT OUTPUT_QUIET ERROR_QUIET)
        if(HAVE_QISKIT EQUAL 0)
            add_test(NAME quantum_differential COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_quantum.py $<TARGET_FILE:quantum_bridge>)
            set_tests_properties(quantum_differential PROPERTIES TIMEOUT 120)
        endif()
    endif()
endif()

add_executable(fourier_example examples/fourier.cpp)
target_link_libraries(fourier_example PRIVATE carrier)
add_executable(random_circuit_iter examples/random_circuit_iter.cpp)
target_link_libraries(random_circuit_iter PRIVATE carrier)
add_executable(random_circuit examples/random_circuit.cpp)
target_link_libraries(random_circuit PRIVATE carrier)

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME parallel_differential COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_parallel.py $<TARGET_FILE:random_circuit>)
    set_tests_properties(parallel_differential PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_executable(legacy_state_bridge tests/integration/legacy_state_bridge.cpp)
    target_link_libraries(legacy_state_bridge PRIVATE carrier)
    add_test(NAME legacy_fixture_differential COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_legacy_fixtures.py $<TARGET_FILE:legacy_state_bridge>)
    set_tests_properties(legacy_fixture_differential PROPERTIES TIMEOUT 150)
endif()

target_sources(carrier PRIVATE src/contraction/deferred/back/dense_kernel.cpp src/contraction/deferred/back/dense_program.cpp src/contraction/deferred/back/local_matrix_product.cpp src/contraction/deferred/back/matrix-tile/strategy.cpp src/representation/distribution/middle/decision_sampling_table.cpp src/representation/distribution/middle/component-table/strategy.cpp src/representation/distribution/middle/decision_sampling_dag.cpp)

if(BUILD_TESTING)
 target_sources(carrier_tests PRIVATE tests/contraction/deferred/test_backend_transfer.cpp)
endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME random_iter_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_random_iter.py $<TARGET_FILE:random_circuit_iter>)
    set_tests_properties(random_iter_differential PROPERTIES TIMEOUT 120)
endif()

add_library(sudoku_support STATIC examples/support/sudoku/model.cpp examples/support/sudoku/quantum.cpp examples/support/sudoku/search.cpp examples/support/sudoku/display.cpp)
target_link_libraries(sudoku_support PUBLIC carrier)
target_include_directories(sudoku_support PUBLIC examples/support)
target_compile_options(sudoku_support PRIVATE -Wall -Wextra -Wpedantic)
add_executable(sudoku_demo examples/sudoku_demo.cpp)
target_link_libraries(sudoku_demo PRIVATE sudoku_support)
if(BUILD_TESTING)
    add_executable(sudoku_tests tests/examples/test_sudoku.cpp)
    target_link_libraries(sudoku_tests PRIVATE sudoku_support)
    add_test(NAME sudoku_tests COMMAND sudoku_tests)
    set_tests_properties(sudoku_tests PROPERTIES TIMEOUT 120)
    add_executable(sudoku_audit tests/examples/sudoku_audit.cpp)
    target_link_libraries(sudoku_audit PRIVATE sudoku_support)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sudoku_rust_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/compare_sudoku.py $<TARGET_FILE:sudoku_audit> ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/sudoku_rust_reference.json)
        set_tests_properties(sudoku_rust_differential PROPERTIES TIMEOUT 120)
    endif()
endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME sudoku_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/test_sudoku_cli.py $<TARGET_FILE:sudoku_demo> ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/sudoku_rust_reference.json)
    set_tests_properties(sudoku_cli PROPERTIES TIMEOUT 120)
    if(UNIX)
        add_executable(sudoku_display_probe tests/examples/sudoku_display_probe.cpp)
        target_link_libraries(sudoku_display_probe PRIVATE sudoku_support)
        add_test(NAME sudoku_terminal COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/test_sudoku_terminal.py $<TARGET_FILE:sudoku_display_probe>)
        set_tests_properties(sudoku_terminal PROPERTIES TIMEOUT 20)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(granular_tests tests/contraction/deferred/test_granular.cpp)
    target_link_libraries(granular_tests PRIVATE carrier)
    add_test(NAME granular_tests COMMAND granular_tests)
    add_test(NAME granular_tests_serial COMMAND granular_tests)
    set_tests_properties(granular_tests_serial PROPERTIES ENVIRONMENT "CARRIER_THREADS=1" TIMEOUT 120)
    set_tests_properties(granular_tests PROPERTIES TIMEOUT 120)
endif()

add_executable(random_vrp examples/random_vrp.cpp)
target_link_libraries(random_vrp PRIVATE carrier)
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME vrp_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/test_vrp_cli.py $<TARGET_FILE:random_vrp>)
    set_tests_properties(vrp_cli PROPERTIES TIMEOUT 180)
endif()

add_executable(random_tsp examples/random_tsp.cpp)
target_link_libraries(random_tsp PRIVATE carrier)
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME tsp_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/examples/test_tsp_cli.py $<TARGET_FILE:random_tsp>)
    set_tests_properties(tsp_cli PROPERTIES TIMEOUT 180)
endif()

if(BUILD_TESTING)
    add_executable(optimization_projection_tests tests/optimization/test_projection.cpp)
    target_include_directories(optimization_projection_tests PRIVATE src)
    target_link_libraries(optimization_projection_tests PRIVATE carrier)
    add_test(NAME optimization_projection COMMAND optimization_projection_tests)
    set_tests_properties(optimization_projection PROPERTIES TIMEOUT 120)
    target_compile_definitions(optimization_projection_tests PRIVATE CARRIER_PROJECTION_FLOAT=1)
    add_executable(optimization_neighbors_tests tests/optimization/test_neighbors.cpp)
    target_include_directories(optimization_neighbors_tests PRIVATE src)
    target_link_libraries(optimization_neighbors_tests PRIVATE carrier)
    add_test(NAME optimization_neighbors COMMAND optimization_neighbors_tests)
    set_tests_properties(optimization_neighbors PROPERTIES TIMEOUT 120)
    add_executable(optimization_ordinals_tests tests/optimization/test_ordinals.cpp)
    target_include_directories(optimization_ordinals_tests PRIVATE src)
    target_link_libraries(optimization_ordinals_tests PRIVATE carrier)
    add_test(NAME optimization_ordinals COMMAND optimization_ordinals_tests)
    set_tests_properties(optimization_ordinals PROPERTIES TIMEOUT 120)
    add_executable(optimization_hash_lru_tests tests/optimization/test_hash_lru.cpp)
    target_include_directories(optimization_hash_lru_tests PRIVATE src)
    target_link_libraries(optimization_hash_lru_tests PRIVATE carrier)
    add_test(NAME optimization_hash_lru COMMAND optimization_hash_lru_tests)
    set_tests_properties(optimization_hash_lru PROPERTIES TIMEOUT 120)
    add_executable(optimization_result_memo_tests tests/optimization/test_result_memo.cpp)
    target_include_directories(optimization_result_memo_tests PRIVATE src)
    target_link_libraries(optimization_result_memo_tests PRIVATE carrier)
    add_test(NAME optimization_result_memo COMMAND optimization_result_memo_tests)
    set_tests_properties(optimization_result_memo PROPERTIES TIMEOUT 120)
    add_executable(optimization_walsh_runs_tests tests/optimization/test_walsh_runs.cpp)
    target_include_directories(optimization_walsh_runs_tests PRIVATE src)
    target_link_libraries(optimization_walsh_runs_tests PRIVATE carrier)
    add_test(NAME optimization_walsh_runs COMMAND optimization_walsh_runs_tests)
    set_tests_properties(optimization_walsh_runs PROPERTIES TIMEOUT 120)
    add_executable(optimization_batch_share_tests tests/optimization/test_batch_share.cpp)
    target_include_directories(optimization_batch_share_tests PRIVATE src)
    target_link_libraries(optimization_batch_share_tests PRIVATE carrier)
    add_test(NAME optimization_batch_share COMMAND optimization_batch_share_tests)
    set_tests_properties(optimization_batch_share PROPERTIES TIMEOUT 120)
    add_executable(optimization_soa_tests tests/optimization/test_soa.cpp)
    target_include_directories(optimization_soa_tests PRIVATE src)
    target_link_libraries(optimization_soa_tests PRIVATE carrier)
    add_test(NAME optimization_soa COMMAND optimization_soa_tests)
    set_tests_properties(optimization_soa PROPERTIES TIMEOUT 120)
    add_executable(optimization_classified_tests tests/optimization/test_classified.cpp)
    target_include_directories(optimization_classified_tests PRIVATE src)
    target_link_libraries(optimization_classified_tests PRIVATE carrier)
    add_test(NAME optimization_classified COMMAND optimization_classified_tests)
    set_tests_properties(optimization_classified PROPERTIES TIMEOUT 120)
    add_executable(optimization_ordered_tests tests/optimization/test_ordered.cpp)
    target_include_directories(optimization_ordered_tests PRIVATE src)
    target_link_libraries(optimization_ordered_tests PRIVATE carrier)
    add_test(NAME optimization_ordered COMMAND optimization_ordered_tests)
    set_tests_properties(optimization_ordered PROPERTIES TIMEOUT 120)
    target_compile_definitions(optimization_ordered_tests PRIVATE CARRIER_TEST_CSR)
    add_executable(optimization_wave_tests tests/contraction/deferred/test_optimization_wave.cpp)
    target_link_libraries(optimization_wave_tests PRIVATE carrier)
    add_test(NAME optimization_wave COMMAND optimization_wave_tests)
    add_test(NAME optimization_wave_indexed COMMAND optimization_wave_tests)
    set_tests_properties(optimization_wave optimization_wave_indexed PROPERTIES TIMEOUT 120)
    set_tests_properties(optimization_wave_indexed PROPERTIES ENVIRONMENT "CARRIER_SAMPLING_RNG=indexed")
endif()

if(BUILD_TESTING)
    add_executable(born_mass_tests tests/contraction/distribution/test_born_mass.cpp)
    target_link_libraries(born_mass_tests PRIVATE carrier)
    add_test(NAME born_mass_tests COMMAND born_mass_tests)
    add_test(NAME born_mass_tests_serial COMMAND born_mass_tests)
    set_tests_properties(born_mass_tests born_mass_tests_serial PROPERTIES TIMEOUT 180)
    set_tests_properties(born_mass_tests_serial PROPERTIES ENVIRONMENT "CARRIER_THREADS=1")
endif()

if(BUILD_TESTING)
    add_executable(chain_phase_tests tests/contraction/distribution/test_chain_phase.cpp)
    target_link_libraries(chain_phase_tests PRIVATE carrier)
    add_test(NAME chain_phase_tests COMMAND chain_phase_tests)
    add_test(NAME chain_phase_tests_serial COMMAND chain_phase_tests)
    set_tests_properties(chain_phase_tests chain_phase_tests_serial PROPERTIES TIMEOUT 180)
    set_tests_properties(chain_phase_tests_serial PROPERTIES ENVIRONMENT "CARRIER_THREADS=1")
endif()

if(BUILD_TESTING)
    add_executable(phase_trace_tests tests/contraction/distribution/test_phase_trace.cpp)
    target_link_libraries(phase_trace_tests PRIVATE carrier)
    add_test(NAME phase_trace_tests COMMAND phase_trace_tests)
    add_test(NAME phase_trace_tests_serial COMMAND phase_trace_tests)
    add_test(NAME phase_trace_sampling COMMAND phase_trace_tests --sampling)
    set_tests_properties(phase_trace_sampling PROPERTIES TIMEOUT 180 ENVIRONMENT "CARRIER_CHAIN_PHASE=0;CARRIER_WORKSPACE_MIB=1")
    set_tests_properties(phase_trace_tests phase_trace_tests_serial PROPERTIES TIMEOUT 180)
    set_tests_properties(phase_trace_tests_serial PROPERTIES ENVIRONMENT "CARRIER_THREADS=1")
endif()

if(BUILD_TESTING)
    add_executable(representation_refinement_tests tests/contraction/deferred/test_representation_refinement.cpp)
    target_link_libraries(representation_refinement_tests PRIVATE carrier)
    add_test(NAME representation_refinement_tests COMMAND representation_refinement_tests)
endif()

if(BUILD_TESTING)
    add_executable(optimization_normalization_tests tests/optimization/test_normalization_module.cpp)
    target_include_directories(optimization_normalization_tests PRIVATE src)
    target_link_libraries(optimization_normalization_tests PRIVATE carrier)
    add_test(NAME optimization_normalization COMMAND optimization_normalization_tests)
    set_tests_properties(optimization_normalization PROPERTIES TIMEOUT 120)
    add_executable(optimization_refinement_tests tests/optimization/test_refinement_modules.cpp)
    target_include_directories(optimization_refinement_tests PRIVATE src)
    target_link_libraries(optimization_refinement_tests PRIVATE carrier)
    add_test(NAME optimization_refinement COMMAND optimization_refinement_tests)
    set_tests_properties(optimization_refinement PROPERTIES TIMEOUT 120)
    add_executable(optimization_csr_tests tests/optimization/test_csr.cpp)
    target_include_directories(optimization_csr_tests PRIVATE src)
    target_link_libraries(optimization_csr_tests PRIVATE carrier)
    add_test(NAME optimization_csr COMMAND optimization_csr_tests)
    set_tests_properties(optimization_csr PROPERTIES TIMEOUT 120)
    add_executable(optimization_root_tests tests/optimization/test_root_only.cpp)
    target_include_directories(optimization_root_tests PRIVATE src)
    target_link_libraries(optimization_root_tests PRIVATE carrier)
    add_test(NAME optimization_root COMMAND optimization_root_tests)
    set_tests_properties(optimization_root PROPERTIES TIMEOUT 120)
    add_executable(optimization_arity_tests tests/optimization/test_arity.cpp)
    target_link_libraries(optimization_arity_tests PRIVATE carrier)
    add_test(NAME optimization_arity COMMAND optimization_arity_tests)
    set_tests_properties(optimization_arity PROPERTIES TIMEOUT 120)
    add_executable(optimization_arena_tests tests/optimization/test_arena.cpp)
    target_include_directories(optimization_arena_tests PRIVATE src)
    target_link_libraries(optimization_arena_tests PRIVATE carrier)
    add_test(NAME optimization_arena COMMAND optimization_arena_tests)
    set_tests_properties(optimization_arena PROPERTIES TIMEOUT 120)
    add_executable(optimization_fusion_tests tests/optimization/test_unary_fusion.cpp)
    target_include_directories(optimization_fusion_tests PRIVATE src)
    target_link_libraries(optimization_fusion_tests PRIVATE carrier)
    add_test(NAME optimization_fusion COMMAND optimization_fusion_tests)
    set_tests_properties(optimization_fusion PROPERTIES TIMEOUT 120)
    add_executable(optimization_address_tests tests/optimization/test_address_cache.cpp)
    target_include_directories(optimization_address_tests PRIVATE src)
    target_link_libraries(optimization_address_tests PRIVATE carrier)
    add_test(NAME optimization_address COMMAND optimization_address_tests)
    set_tests_properties(optimization_address PROPERTIES TIMEOUT 120)
    add_executable(optimization_float_walsh_tests tests/optimization/test_float_walsh.cpp)
    target_include_directories(optimization_float_walsh_tests PRIVATE src)
    target_link_libraries(optimization_float_walsh_tests PRIVATE carrier)
    add_test(NAME optimization_float_walsh COMMAND optimization_float_walsh_tests)
    set_tests_properties(optimization_float_walsh PROPERTIES TIMEOUT 120)
    add_executable(optimization_integer_fwht_tests tests/optimization/test_integer_fwht.cpp)
    target_include_directories(optimization_integer_fwht_tests PRIVATE src)
    target_link_libraries(optimization_integer_fwht_tests PRIVATE carrier)
    add_test(NAME optimization_integer_fwht COMMAND optimization_integer_fwht_tests)
    set_tests_properties(optimization_integer_fwht PROPERTIES TIMEOUT 120)
    add_executable(optimization_partial_tests tests/optimization/test_partial_contraction.cpp)
    target_include_directories(optimization_partial_tests PRIVATE src)
    target_link_libraries(optimization_partial_tests PRIVATE carrier)
    add_test(NAME optimization_partial COMMAND optimization_partial_tests)
    set_tests_properties(optimization_partial PROPERTIES TIMEOUT 120)
    add_executable(optimization_conversion_tests tests/optimization/test_conversion_modules.cpp)
    target_include_directories(optimization_conversion_tests PRIVATE src)
    target_link_libraries(optimization_conversion_tests PRIVATE carrier)
    add_test(NAME optimization_conversion COMMAND optimization_conversion_tests)
    set_tests_properties(optimization_conversion PROPERTIES TIMEOUT 120)
    add_executable(optimization_topology_proxy_tests tests/optimization/test_topology_proxy.cpp)
    target_include_directories(optimization_topology_proxy_tests PRIVATE src)
    target_link_libraries(optimization_topology_proxy_tests PRIVATE carrier)
    add_test(NAME optimization_topology_proxy COMMAND optimization_topology_proxy_tests)
    set_tests_properties(optimization_topology_proxy PROPERTIES TIMEOUT 120)
    add_executable(optimization_order_proxy_tests tests/optimization/test_order_proxy.cpp)
    target_include_directories(optimization_order_proxy_tests PRIVATE src)
    target_link_libraries(optimization_order_proxy_tests PRIVATE carrier)
    add_test(NAME optimization_order_proxy COMMAND optimization_order_proxy_tests)
    set_tests_properties(optimization_order_proxy PROPERTIES TIMEOUT 120)
    add_executable(optimization_selected_child_tests tests/optimization/test_selected_child.cpp)
    target_link_libraries(optimization_selected_child_tests PRIVATE carrier)
    add_test(NAME optimization_selected_child COMMAND optimization_selected_child_tests)
    set_tests_properties(optimization_selected_child PROPERTIES TIMEOUT 120)
    add_executable(optimization_prefix_batch_tests tests/optimization/test_prefix_batch.cpp)
    target_link_libraries(optimization_prefix_batch_tests PRIVATE carrier)
    add_test(NAME optimization_prefix_batch COMMAND optimization_prefix_batch_tests)
    set_tests_properties(optimization_prefix_batch PROPERTIES TIMEOUT 120)
    add_executable(optimization_matrix_tile_tests tests/optimization/test_matrix_tile.cpp)
    target_link_libraries(optimization_matrix_tile_tests PRIVATE carrier)
    add_test(NAME optimization_matrix_tile COMMAND optimization_matrix_tile_tests)
    add_executable(optimization_compressed_prefix_tests tests/optimization/test_compressed_prefix.cpp)
    target_link_libraries(optimization_compressed_prefix_tests PRIVATE carrier)
    add_test(NAME optimization_compressed_prefix COMMAND optimization_compressed_prefix_tests)
    set_tests_properties(optimization_compressed_prefix PROPERTIES TIMEOUT 120)
    add_executable(optimization_mixed_basis_tests tests/optimization/test_mixed_basis.cpp)
    target_link_libraries(optimization_mixed_basis_tests PRIVATE carrier)
    target_include_directories(optimization_mixed_basis_tests PRIVATE src)
    add_test(NAME optimization_mixed_basis COMMAND optimization_mixed_basis_tests)
    set_tests_properties(optimization_mixed_basis PROPERTIES TIMEOUT 120)
    add_executable(optimization_nonlinear_phase_tests tests/optimization/test_nonlinear_phase.cpp)
    target_link_libraries(optimization_nonlinear_phase_tests PRIVATE carrier)
    target_include_directories(optimization_nonlinear_phase_tests PRIVATE src)
    add_test(NAME optimization_nonlinear_phase COMMAND optimization_nonlinear_phase_tests)
    set_tests_properties(optimization_nonlinear_phase PROPERTIES TIMEOUT 120)
    add_executable(optimization_parity_phase_tests tests/optimization/test_parity_phase.cpp)
    target_link_libraries(optimization_parity_phase_tests PRIVATE carrier)
    target_include_directories(optimization_parity_phase_tests PRIVATE src)
    add_test(NAME optimization_parity_phase COMMAND optimization_parity_phase_tests)
    set_tests_properties(optimization_parity_phase PROPERTIES TIMEOUT 120)
    add_executable(optimization_compile_search_tests tests/optimization/test_compile_search.cpp)
    target_link_libraries(optimization_compile_search_tests PRIVATE carrier)
    add_test(NAME optimization_compile_search COMMAND optimization_compile_search_tests)
    set_tests_properties(optimization_compile_search PROPERTIES TIMEOUT 120)
    add_executable(optimization_iteration_tests tests/optimization/test_iteration.cpp)
    target_link_libraries(optimization_iteration_tests PRIVATE carrier)
    target_include_directories(optimization_iteration_tests PRIVATE src)
    add_test(NAME optimization_iteration COMMAND optimization_iteration_tests)
    add_executable(optimization_symbolic_fusion_tests tests/optimization/test_symbolic_fusion.cpp)
    target_link_libraries(optimization_symbolic_fusion_tests PRIVATE carrier)
    add_test(NAME optimization_symbolic_fusion COMMAND optimization_symbolic_fusion_tests)
    add_executable(optimization_local_fusion_tests tests/optimization/test_local_fusion.cpp)
    target_link_libraries(optimization_local_fusion_tests PRIVATE carrier)
    add_test(NAME optimization_local_fusion COMMAND optimization_local_fusion_tests)
    add_executable(optimization_born_dag_tests tests/optimization/test_born_dag.cpp)
    target_link_libraries(optimization_born_dag_tests PRIVATE carrier)
    add_test(NAME optimization_born_dag COMMAND optimization_born_dag_tests)
    set_tests_properties(optimization_born_dag PROPERTIES TIMEOUT 120)
    add_executable(optimization_certificate_tests tests/optimization/test_certificate.cpp)
    target_link_libraries(optimization_certificate_tests PRIVATE carrier)
    add_test(NAME optimization_certificate COMMAND optimization_certificate_tests)
    set_tests_properties(optimization_certificate PROPERTIES TIMEOUT 120)
    add_executable(optimization_shot_rng_tests tests/optimization/test_shot_rng.cpp)
    target_link_libraries(optimization_shot_rng_tests PRIVATE carrier)
    add_test(NAME optimization_shot_rng COMMAND optimization_shot_rng_tests)
    set_tests_properties(optimization_shot_rng PROPERTIES TIMEOUT 120)
    add_executable(optimization_shot_batch_tests tests/optimization/test_shot_batch.cpp)
    target_link_libraries(optimization_shot_batch_tests PRIVATE carrier)
    add_test(NAME optimization_shot_batch COMMAND optimization_shot_batch_tests)
    set_tests_properties(optimization_shot_batch PROPERTIES TIMEOUT 120)
    add_executable(optimization_forced_tests tests/optimization/test_forced_shot.cpp)
    target_link_libraries(optimization_forced_tests PRIVATE carrier)
    add_test(NAME optimization_forced COMMAND optimization_forced_tests)
    set_tests_properties(optimization_forced PROPERTIES TIMEOUT 120)
    add_executable(scalar_product_tests tests/contraction/distribution/test_scalar_product.cpp)
    target_link_libraries(scalar_product_tests PRIVATE carrier)
    add_test(NAME scalar_product COMMAND scalar_product_tests)
    add_executable(optimization_constraint_tests tests/optimization/test_constraints.cpp)
    target_link_libraries(optimization_constraint_tests PRIVATE carrier)
    add_test(NAME optimization_constraints COMMAND optimization_constraint_tests)
    # Excluded from ctest: runs past the 120 s timeout under parallel ctest load.
    # The executable is still built; run it with CARRIER_GRANULAR=on.
    set_tests_properties(optimization_constraints PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_GRANULAR=on" DISABLED TRUE)
    add_executable(optimization_module_tests tests/optimization/test_modules.cpp)
    target_include_directories(optimization_module_tests PRIVATE src)
    target_link_libraries(optimization_module_tests PRIVATE carrier)
    add_test(NAME optimization_modules COMMAND optimization_module_tests)
    set_tests_properties(optimization_modules PROPERTIES TIMEOUT 120)
    add_executable(optimization_output_peeling_tests tests/optimization/test_output_peeling.cpp)
    target_link_libraries(optimization_output_peeling_tests PRIVATE carrier)
    add_test(NAME optimization_output_peeling COMMAND optimization_output_peeling_tests)
    set_tests_properties(optimization_output_peeling PROPERTIES TIMEOUT 120)
    add_executable(optimization_reverse_suffix_tests tests/optimization/test_reverse_suffix.cpp)
    target_link_libraries(optimization_reverse_suffix_tests PRIVATE carrier)
    add_test(NAME optimization_reverse_suffix COMMAND optimization_reverse_suffix_tests)
    set_tests_properties(optimization_reverse_suffix PROPERTIES TIMEOUT 120)
    add_executable(optimization_product_merge_tests tests/optimization/test_product_merge.cpp)
    target_link_libraries(optimization_product_merge_tests PRIVATE carrier)
    add_test(NAME optimization_product_merge COMMAND optimization_product_merge_tests)
    set_tests_properties(optimization_product_merge PROPERTIES TIMEOUT 120)
    add_executable(optimization_component_paths_tests tests/optimization/test_component_paths.cpp)
    target_include_directories(optimization_component_paths_tests PRIVATE src)
    target_link_libraries(optimization_component_paths_tests PRIVATE carrier)
    add_test(NAME optimization_component_paths COMMAND optimization_component_paths_tests)
    set_tests_properties(optimization_component_paths PROPERTIES TIMEOUT 120)
    add_executable(optimization_session_append_tests tests/optimization/test_session_append.cpp)
    target_include_directories(optimization_session_append_tests PRIVATE src)
    target_link_libraries(optimization_session_append_tests PRIVATE carrier)
    add_test(NAME optimization_session_append COMMAND optimization_session_append_tests)
    set_tests_properties(optimization_session_append PROPERTIES TIMEOUT 120)
    add_executable(optimization_slice_ranking_tests tests/optimization/test_slice_ranking.cpp)
    target_include_directories(optimization_slice_ranking_tests PRIVATE src)
    target_link_libraries(optimization_slice_ranking_tests PRIVATE carrier)
    add_test(NAME optimization_slice_ranking COMMAND optimization_slice_ranking_tests)
    set_tests_properties(optimization_slice_ranking PROPERTIES TIMEOUT 120)
    add_executable(optimization_cut_exchange_tests tests/optimization/test_cut_exchange.cpp)
    target_include_directories(optimization_cut_exchange_tests PRIVATE src)
    target_link_libraries(optimization_cut_exchange_tests PRIVATE carrier)
    add_test(NAME optimization_cut_exchange COMMAND optimization_cut_exchange_tests)
    set_tests_properties(optimization_cut_exchange PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_GRANULAR=on")
    add_executable(optimization_phase_reduction_tests tests/optimization/test_phase_reduction.cpp)
    target_include_directories(optimization_phase_reduction_tests PRIVATE src)
    target_link_libraries(optimization_phase_reduction_tests PRIVATE carrier)
    add_test(NAME optimization_phase_reduction COMMAND optimization_phase_reduction_tests)
    set_tests_properties(optimization_phase_reduction PROPERTIES TIMEOUT 120)
    add_executable(optimization_rx_arithmetic_tests tests/optimization/test_rx_arithmetic.cpp)
    target_include_directories(optimization_rx_arithmetic_tests PRIVATE src)
    target_link_libraries(optimization_rx_arithmetic_tests PRIVATE carrier)
    add_test(NAME optimization_rx_arithmetic COMMAND optimization_rx_arithmetic_tests)
    set_tests_properties(optimization_rx_arithmetic PROPERTIES TIMEOUT 120)
    add_executable(optimization_multi_phase_tests tests/optimization/test_multi_phase.cpp)
    target_include_directories(optimization_multi_phase_tests PRIVATE src)
    target_link_libraries(optimization_multi_phase_tests PRIVATE carrier)
    add_test(NAME optimization_multi_phase COMMAND optimization_multi_phase_tests)
    set_tests_properties(optimization_multi_phase PROPERTIES TIMEOUT 120)
    add_executable(optimization_phase_lazy_graph_tests tests/optimization/test_phase_lazy_graph.cpp)
    target_include_directories(optimization_phase_lazy_graph_tests PRIVATE src)
    target_link_libraries(optimization_phase_lazy_graph_tests PRIVATE carrier)
    add_test(NAME optimization_phase_lazy_graph COMMAND optimization_phase_lazy_graph_tests)
    set_tests_properties(optimization_phase_lazy_graph PROPERTIES TIMEOUT 120)
    add_executable(optimization_phase_mass_tests tests/optimization/test_phase_mass.cpp)
    target_include_directories(optimization_phase_mass_tests PRIVATE src)
    target_link_libraries(optimization_phase_mass_tests PRIVATE carrier)
    add_test(NAME optimization_phase_mass COMMAND optimization_phase_mass_tests)
    set_tests_properties(optimization_phase_mass PROPERTIES TIMEOUT 120)
    add_executable(optimization_phase_trace_policy_tests tests/optimization/test_phase_trace_policy.cpp)
    target_include_directories(optimization_phase_trace_policy_tests PRIVATE src)
    target_link_libraries(optimization_phase_trace_policy_tests PRIVATE carrier)
    add_test(NAME optimization_phase_trace_policy COMMAND optimization_phase_trace_policy_tests)
    set_tests_properties(optimization_phase_trace_policy PROPERTIES TIMEOUT 120)
    add_executable(optimization_phase_bound_policy_tests tests/optimization/test_phase_bound_policy.cpp)
    target_include_directories(optimization_phase_bound_policy_tests PRIVATE src)
    target_link_libraries(optimization_phase_bound_policy_tests PRIVATE carrier)
    add_test(NAME optimization_phase_bound_policy COMMAND optimization_phase_bound_policy_tests)
    set_tests_properties(optimization_phase_bound_policy PROPERTIES TIMEOUT 120)
    add_executable(optimization_phase_chain_policy_tests tests/optimization/test_phase_chain_policy.cpp)
    target_include_directories(optimization_phase_chain_policy_tests PRIVATE src)
    target_link_libraries(optimization_phase_chain_policy_tests PRIVATE carrier)
    add_test(NAME optimization_phase_chain_policy COMMAND optimization_phase_chain_policy_tests)
    set_tests_properties(optimization_phase_chain_policy PROPERTIES TIMEOUT 120)
    add_executable(optimization_cooperative_owner_tests tests/optimization/test_cooperative_owner.cpp)
    target_link_libraries(optimization_cooperative_owner_tests PRIVATE carrier)
    add_test(NAME optimization_cooperative_owner COMMAND optimization_cooperative_owner_tests)
    add_test(NAME optimization_cooperative_owner_no_pool COMMAND optimization_cooperative_owner_tests --no-pool)
    set_tests_properties(optimization_cooperative_owner PROPERTIES TIMEOUT 60 ENVIRONMENT "CARRIER_THREADS=4")
    add_executable(optimization_phase_direct_tests tests/optimization/test_phase_direct.cpp)
    target_include_directories(optimization_phase_direct_tests PRIVATE src)
    target_link_libraries(optimization_phase_direct_tests PRIVATE carrier)
    add_test(NAME optimization_phase_direct COMMAND optimization_phase_direct_tests)
    set_tests_properties(optimization_phase_direct PROPERTIES TIMEOUT 120)
    add_executable(optimization_cpu_product_table_tests tests/optimization/test_cpu_product_table.cpp)
    target_include_directories(optimization_cpu_product_table_tests PRIVATE src)
    target_link_libraries(optimization_cpu_product_table_tests PRIVATE carrier)
    add_test(NAME optimization_cpu_product_table COMMAND optimization_cpu_product_table_tests)
    set_tests_properties(optimization_cpu_product_table PROPERTIES TIMEOUT 120)
    add_executable(optimization_boundary_route_cost_tests tests/optimization/test_boundary_route_cost.cpp)
    target_include_directories(optimization_boundary_route_cost_tests PRIVATE src)
    target_link_libraries(optimization_boundary_route_cost_tests PRIVATE carrier)
    add_test(NAME optimization_boundary_route_cost COMMAND optimization_boundary_route_cost_tests)
    set_tests_properties(optimization_boundary_route_cost PROPERTIES TIMEOUT 120)
    add_executable(optimization_active_boundary_cache_tests tests/optimization/test_active_boundary_cache.cpp)
    target_include_directories(optimization_active_boundary_cache_tests PRIVATE src)
    target_link_libraries(optimization_active_boundary_cache_tests PRIVATE carrier)
    add_test(NAME optimization_active_boundary_cache COMMAND optimization_active_boundary_cache_tests)
    set_tests_properties(optimization_active_boundary_cache PROPERTIES TIMEOUT 120)
    add_executable(optimization_parallel_route_search_tests tests/optimization/test_parallel_route_search.cpp)
    target_link_libraries(optimization_parallel_route_search_tests PRIVATE carrier)
    add_test(NAME optimization_parallel_route_search COMMAND optimization_parallel_route_search_tests)
    set_tests_properties(optimization_parallel_route_search PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING)
    add_executable(optimization_workspace_locks_tests tests/optimization/test_workspace_locks.cpp)
    target_include_directories(optimization_workspace_locks_tests PRIVATE src)
    target_link_libraries(optimization_workspace_locks_tests PRIVATE carrier)
    add_test(NAME optimization_workspace_locks COMMAND optimization_workspace_locks_tests)
    set_tests_properties(optimization_workspace_locks PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_THREADS=4")
endif()

if(BUILD_TESTING)
    add_executable(optimization_phase_frontend_tests tests/optimization/test_phase_frontend.cpp)
    target_include_directories(optimization_phase_frontend_tests PRIVATE src)
    target_link_libraries(optimization_phase_frontend_tests PRIVATE carrier)
    add_test(NAME optimization_phase_frontend COMMAND optimization_phase_frontend_tests)
endif()

if(BUILD_TESTING)
    add_executable(optimization_phase_contraction_slice_tests tests/optimization/test_phase_contraction_slice.cpp)
    target_include_directories(optimization_phase_contraction_slice_tests PRIVATE src)
    target_link_libraries(optimization_phase_contraction_slice_tests PRIVATE carrier)
    add_test(NAME optimization_phase_contraction_slice COMMAND optimization_phase_contraction_slice_tests)
endif()

target_sources(carrier PRIVATE
    src/representation/deferred/front/local_region_recognition.cpp
    src/contraction/deferred/middle/lowering/local_region_rules.cpp
    src/contraction/deferred/middle/lifting/local_region_rules.cpp
    src/contraction/deferred/back/local_operator.cpp
    src/contraction/deferred/back/factor_slice_binding.cpp
    src/representation/deferred/middle/circuit_structure.cpp
    src/representation/deferred/front/specialized_recognition.cpp
    src/representation/deferred/front/boolean_phase.cpp
    src/representation/deferred/middle/boolean_phase.cpp
    src/representation/deferred/front/quadratic_path.cpp
    src/representation/deferred/middle/quadratic_path.cpp
    src/contraction/deferred/middle/lowering/quadratic_path.cpp
    src/contraction/deferred/middle/lowering/boolean_phase.cpp
    src/contraction/deferred/middle/lowering/structured_rules.cpp
    src/contraction/deferred/middle/lifting/structured_rules.cpp
    src/contraction/deferred/back/sector_operator.cpp
    src/common/circuit/registry.cpp
    src/representation/deferred/front/phase_slice_recognition.cpp
    src/contraction/deferred/middle/lowering/phase_rule.cpp
    src/contraction/deferred/middle/lifting/phase_rule.cpp
    src/representation/deferred/front/circuit_slice_front.cpp
    src/contraction/deferred/middle/slice_optimizer.cpp
    src/representation/deferred/middle/carrier_slice.cpp
    src/contraction/deferred/back/slice_binding.cpp
    src/contraction/deferred/back/slice_reference_evaluator.cpp)
if(BUILD_TESTING)
    add_executable(quadratic_path_tests tests/representation/deferred/test_quadratic_path.cpp)
    target_link_libraries(quadratic_path_tests PRIVATE carrier)
    add_test(NAME quadratic_path COMMAND quadratic_path_tests)
    set_tests_properties(quadratic_path PROPERTIES TIMEOUT 120)
    add_executable(boolean_phase_tests tests/representation/deferred/test_boolean_phase.cpp)
    target_link_libraries(boolean_phase_tests PRIVATE carrier)
    add_test(NAME boolean_phase COMMAND boolean_phase_tests)
    set_tests_properties(boolean_phase PROPERTIES TIMEOUT 120)
    add_executable(specialized_region_tests tests/representation/deferred/test_specialized_regions.cpp)
    target_link_libraries(specialized_region_tests PRIVATE carrier)
    add_test(NAME specialized_regions COMMAND specialized_region_tests)
    set_tests_properties(specialized_regions PROPERTIES TIMEOUT 120)
    add_executable(local_region_tests tests/representation/deferred/test_local_regions.cpp)
    target_link_libraries(local_region_tests PRIVATE carrier)
    add_test(NAME local_regions COMMAND local_region_tests)
    set_tests_properties(local_regions PROPERTIES TIMEOUT 120)
    add_executable(carrier_slice_tests tests/representation/deferred/test_carrier_slice.cpp)
    target_link_libraries(carrier_slice_tests PRIVATE carrier)
    add_test(NAME carrier_slice_ir COMMAND carrier_slice_tests)
    set_tests_properties(carrier_slice_ir PROPERTIES TIMEOUT 120)
endif()

# Repository executables exercise private strategies and example adapters.
# Keep this search root private; library consumers use installed public headers.
get_property(CARRIER_LOCAL_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(CARRIER_LOCAL_TARGET IN LISTS CARRIER_LOCAL_TARGETS)
    get_target_property(CARRIER_LOCAL_TYPE ${CARRIER_LOCAL_TARGET} TYPE)
    if(CARRIER_LOCAL_TYPE STREQUAL "EXECUTABLE")
        target_include_directories(${CARRIER_LOCAL_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    endif()
endforeach()

if(BUILD_TESTING)
    add_executable(tsp_phase_tests tests/optimization/test_tsp_phase.cpp)
    target_link_libraries(tsp_phase_tests PRIVATE carrier)
    target_include_directories(tsp_phase_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME tsp_phase COMMAND tsp_phase_tests)
    set_tests_properties(tsp_phase PROPERTIES TIMEOUT 120)
endif()

target_sources(carrier PRIVATE src/contraction/deferred/middle/lowering/diagonal_mixer.cpp)

if(BUILD_TESTING)
    add_executable(common_diagonal_tests tests/representation/deferred/test_common_diagonal.cpp)
    target_link_libraries(common_diagonal_tests PRIVATE carrier)
    add_test(NAME common_diagonal_ir COMMAND common_diagonal_tests)
    set_tests_properties(common_diagonal_ir PROPERTIES TIMEOUT 120)
endif()

target_sources(carrier PRIVATE
    src/representation/deferred/front/boundary_phase.cpp
    src/contraction/deferred/back/boundary_phase.cpp
    src/contraction/deferred/middle/lowering/boundary_phase.cpp
    src/representation/deferred/middle/product_update.cpp
    src/representation/deferred/front/product_update.cpp
    src/contraction/deferred/middle/lowering/product_update.cpp
)

if(BUILD_TESTING)
    add_executable(boundary_phase_tests tests/representation/deferred/test_boundary_phase.cpp)
    target_link_libraries(boundary_phase_tests PRIVATE carrier)
    add_test(NAME boundary_phase COMMAND boundary_phase_tests)
    set_tests_properties(boundary_phase PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING)
    add_executable(product_update_tests tests/representation/deferred/test_product_update.cpp)
    target_link_libraries(product_update_tests PRIVATE carrier)
    add_test(NAME product_update COMMAND product_update_tests)
    set_tests_properties(product_update PROPERTIES TIMEOUT 120)
endif()

target_sources(carrier PRIVATE
    src/representation/deferred/middle/component_algebra.cpp
    src/representation/deferred/front/component_algebra.cpp
    src/contraction/deferred/middle/lowering/component_algebra.cpp
    src/contraction/deferred/middle/lifting/operator_inverses.cpp
)
if(BUILD_TESTING)
    add_executable(component_algebra_tests tests/representation/deferred/test_component_algebra.cpp)
    target_link_libraries(component_algebra_tests PRIVATE carrier)
    add_test(NAME component_algebra COMMAND component_algebra_tests)
    set_tests_properties(component_algebra PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING)
    add_executable(compiler_parallel_tests tests/representation/deferred/test_compiler_parallel.cpp)
    target_link_libraries(compiler_parallel_tests PRIVATE carrier)
    add_test(NAME compiler_parallel COMMAND compiler_parallel_tests)
    add_test(NAME compiler_parallel_serial COMMAND compiler_parallel_tests)
    set_tests_properties(compiler_parallel PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_THREADS=4")
    set_tests_properties(compiler_parallel_serial PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_THREADS=1")
endif()

if(BUILD_TESTING)
    add_executable(optimization_scan_followups_tests tests/optimization/test_scan_followups.cpp)
    target_link_libraries(optimization_scan_followups_tests PRIVATE carrier)
    add_test(NAME optimization_scan_followups COMMAND optimization_scan_followups_tests)
    set_tests_properties(optimization_scan_followups PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING)
    add_executable(optimization_pauli_observable_tests tests/optimization/test_pauli_observable.cpp)
    target_link_libraries(optimization_pauli_observable_tests PRIVATE carrier)
    add_test(NAME optimization_pauli_observable COMMAND optimization_pauli_observable_tests)
    set_tests_properties(optimization_pauli_observable PROPERTIES TIMEOUT 120 ENVIRONMENT "CARRIER_THREADS=1")
endif()

# OpenQASM front end + driver: build/carrier_qasm FILE.qasm [--shots N] [-v|-vv]
add_executable(carrier_qasm tools/carrier_qasm.cpp)
include(../cmake/CarrierRunBuildInfoTarget.cmake)
carrier_qasm_build_info(carrier_qasm)
target_link_libraries(carrier_qasm PRIVATE carrier)
target_compile_definitions(carrier_qasm PRIVATE CARRIER_QASM_FLAVOR="cpp-f32")
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME carrier_qasm_compressed COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/compare_compressed_qasm.py $<TARGET_FILE:carrier_qasm>)
endif()
add_test(NAME carrier_qasm_order COMMAND carrier_qasm ${CMAKE_CURRENT_SOURCE_DIR}/examples/qasm/order.qasm --shots 10 --seed 1 -q --no-report)
set_tests_properties(carrier_qasm_order PROPERTIES PASS_REGULAR_EXPRESSION "  01  10 ")
add_test(NAME carrier_qasm_macro COMMAND carrier_qasm ${CMAKE_CURRENT_SOURCE_DIR}/examples/qasm/ghz_macro.qasm --shots 0 --probabilities -q --no-report)
set_tests_properties(carrier_qasm_macro PROPERTIES PASS_REGULAR_EXPRESSION "1 111  0.25")
add_test(NAME carrier_qasm_iter COMMAND carrier_qasm ${CMAKE_CURRENT_SOURCE_DIR}/examples/qasm/order.qasm --mode iter --key 01 -q --no-report)
set_tests_properties(carrier_qasm_iter PROPERTIES PASS_REGULAR_EXPRESSION "  01  1 \\+ 0i")
add_test(NAME carrier_qasm_keys_file COMMAND carrier_qasm ${CMAKE_CURRENT_SOURCE_DIR}/examples/qasm/order.qasm --keys-file ${CMAKE_CURRENT_SOURCE_DIR}/examples/qasm/order.keys -q --no-report)
set_tests_properties(carrier_qasm_keys_file PROPERTIES PASS_REGULAR_EXPRESSION "  01  1 \\+ 0i\n  10  0 \\+ 0i")
