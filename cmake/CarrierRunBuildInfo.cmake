find_package(Git QUIET)
set(carrier_commit "unknown")
set(carrier_worktree "unknown")
if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
        WORKING_DIRECTORY "${CARRIER_ROOT}"
        OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE revision_result ERROR_QUIET)
    if(revision_result EQUAL 0)
        set(carrier_commit "${revision}")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=normal
                    -- "${CARRIER_SOURCE}" "${CARRIER_ROOT}/cmake"
            WORKING_DIRECTORY "${CARRIER_ROOT}"
            OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE status_result ERROR_QUIET)
        if(status_result EQUAL 0)
            if(changes STREQUAL "")
                set(carrier_worktree "clean")
            else()
                set(carrier_worktree "dirty")
            endif()
        endif()
    endif()
endif()

get_filename_component(output_dir "${CARRIER_OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${output_dir}")
file(WRITE "${CARRIER_OUTPUT}.tmp"
    "#pragma once\n#define CARRIER_BUILD_COMMIT \"${carrier_commit}\"\n#define CARRIER_BUILD_WORKTREE \"${carrier_worktree}\"\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${CARRIER_OUTPUT}.tmp" "${CARRIER_OUTPUT}" RESULT_VARIABLE copy_result)
file(REMOVE "${CARRIER_OUTPUT}.tmp")
if(NOT copy_result EQUAL 0)
    message(FATAL_ERROR "Could not write Carrier build metadata")
endif()
