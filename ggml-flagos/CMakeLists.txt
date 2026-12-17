cmake_minimum_required(VERSION 3.18)

if (NOT DEFINED GGML_SRC_DIR)
    set(GGML_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
if (NOT DEFINED GGML_INCLUDE_DIR)
    set(GGML_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/ggml/include")
endif()

set(FLAGOS_SOURCES
    flagos-provider.cpp
    flagos-provider.h
    flagos-registry.h
    flagos-registry.cpp
    flagos-target.cpp
    flagos-target.h
    ggml-flagos.h)

set(FLAGOS_PRIVATE_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
set(FLAGOS_PRIVATE_LIBRARIES)
set(FLAGOS_PRIVATE_DEFINITIONS)

include(core/core.cmake)

if (GGML_FLAGOS_SPACEMIT)
    include(providers/spacemit/provider.cmake)
endif()
if (GGML_FLAGOS_ILUVATAR)
    include(providers/iluvatar/provider.cmake)
endif()
if (GGML_FLAGOS_CPU_AARCH64)
    include(providers/cpu-aarch64/provider.cmake)
endif()

if (NOT GGML_FLAGOS_SPACEMIT AND NOT GGML_FLAGOS_ILUVATAR AND NOT GGML_FLAGOS_CPU_AARCH64)
    message(STATUS "FlagOS: building provider-neutral core with no device provider")
endif()

ggml_add_backend_library(ggml-flagos ${FLAGOS_SOURCES})
target_include_directories(ggml-flagos PRIVATE ${FLAGOS_PRIVATE_INCLUDE_DIRS})
target_link_libraries(ggml-flagos PRIVATE ${FLAGOS_PRIVATE_LIBRARIES})
target_compile_definitions(ggml-flagos PRIVATE ${FLAGOS_PRIVATE_DEFINITIONS})
if (GGML_FLAGOS_SPACEMIT)
    include(providers/spacemit/plugin.cmake)
endif()
if (GGML_FLAGOS_ILUVATAR)
    include(providers/iluvatar/plugin.cmake)
endif()

# In static mode ggml-backend-reg.cpp includes the backend's public registry
# header while compiling the core ggml target.  Keep that include path private
# for the dynamic plugin, but propagate it to the core static target.
if (NOT GGML_BACKEND_DL)
    target_include_directories(ggml PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

add_executable(flagos-check-provider EXCLUDE_FROM_ALL
    flagos-provider.cpp
    flagos-target.cpp
    tests/check_provider.cpp)
target_include_directories(flagos-check-provider PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
target_link_libraries(flagos-check-provider PRIVATE ggml-base)

add_executable(flagos-check-target EXCLUDE_FROM_ALL
    flagos-target.cpp
    tests/check_target.cpp)
target_include_directories(flagos-check-target PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${GGML_INCLUDE_DIR}")

add_executable(flagos-check-registry EXCLUDE_FROM_ALL
    flagos-provider.cpp
    flagos-target.cpp
    flagos-registry.cpp
    tests/check_registry.cpp)
target_include_directories(flagos-check-registry PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
target_compile_definitions(flagos-check-registry PRIVATE GGML_FLAGOS_HAVE_SPACEMIT GGML_FLAGOS_HAVE_ILUVATAR)
target_link_libraries(flagos-check-registry PRIVATE ggml)

add_executable(flagos-check-core EXCLUDE_FROM_ALL
    flagos-provider.cpp
    flagos-target.cpp
    flagos-registry.cpp
    core/flagos-core-plan.cpp
    core/flagos-core-diagnostics.cpp
    core/flagos-core-loader.cpp
    core/flagos-core-backend.cpp
    tests/check_core.cpp)
target_include_directories(flagos-check-core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
target_link_libraries(flagos-check-core PRIVATE ggml ${CMAKE_DL_LIBS} Threads::Threads)

set(FLAGOS_CHECK_TARGETS
    flagos-check-provider
    flagos-check-target
    flagos-check-registry
    flagos-check-core)

add_test(NAME flagos-check-provider COMMAND flagos-check-provider)
add_test(NAME flagos-check-target   COMMAND flagos-check-target)
add_test(NAME flagos-check-registry COMMAND flagos-check-registry)
add_test(NAME flagos-check-core     COMMAND flagos-check-core)
set_tests_properties(
    flagos-check-provider flagos-check-target flagos-check-registry flagos-check-core
    PROPERTIES LABELS "flagos")

if (GGML_FLAGOS_SPACEMIT)
    if (GGML_BACKEND_DL)
        # ggml-flagos and ggml-cpu are modules here: the core is compiled in, as Common's checks do, and the program
        # loads the CPU module by its path; the core finds the plugin beside this executable
        add_executable(flagos-check-spacemit EXCLUDE_FROM_ALL providers/spacemit/tests/check_spacemit.cpp ${FLAGOS_SOURCES})
        target_include_directories(flagos-check-spacemit PRIVATE ${FLAGOS_PRIVATE_INCLUDE_DIRS})
        target_compile_definitions(flagos-check-spacemit PRIVATE ${FLAGOS_PRIVATE_DEFINITIONS}
            FLAGOS_SPACEMIT_CPU_MODULE="$<TARGET_FILE:ggml-cpu>")
        target_link_libraries(flagos-check-spacemit PRIVATE ggml ${FLAGOS_PRIVATE_LIBRARIES} Threads::Threads)
        add_dependencies(flagos-check-spacemit ggml-cpu flagos-provider-spacemit)
    else()
        add_executable(flagos-check-spacemit EXCLUDE_FROM_ALL providers/spacemit/tests/check_spacemit.cpp)
        target_link_libraries(flagos-check-spacemit PRIVATE ggml ggml-flagos Threads::Threads)
    endif()
    target_include_directories(flagos-check-spacemit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
    include(providers/spacemit/tests.cmake)
    list(APPEND FLAGOS_CHECK_TARGETS flagos-check-spacemit)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64" OR FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
        add_test(NAME flagos-check-spacemit COMMAND flagos-check-spacemit --expect-device)
    else()
        add_test(NAME flagos-check-spacemit COMMAND flagos-check-spacemit)
    endif()
    set_tests_properties(flagos-check-spacemit PROPERTIES LABELS "flagos")

    add_executable(flagos-spacemit-op-bench EXCLUDE_FROM_ALL
        providers/spacemit/tools/spacemit_op_bench.cpp)
    target_link_libraries(flagos-spacemit-op-bench PRIVATE ggml Threads::Threads)
    add_dependencies(flagos-spacemit-op-bench ggml-flagos flagos-provider-spacemit)
    if (GGML_BACKEND_DL)
        add_dependencies(flagos-spacemit-op-bench ggml-cpu)
    endif()
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(providers/spacemit/tools/spacemit_op_bench.cpp PROPERTIES
            COMPILE_OPTIONS "-Wno-deprecated-declarations")
    endif()
endif()

if (GGML_FLAGOS_ILUVATAR)
    if (GGML_BACKEND_DL)
        add_executable(flagos-check-iluvatar EXCLUDE_FROM_ALL providers/iluvatar/tests/check_iluvatar.cpp ${FLAGOS_SOURCES})
        target_include_directories(flagos-check-iluvatar PRIVATE ${FLAGOS_PRIVATE_INCLUDE_DIRS})
        target_compile_definitions(flagos-check-iluvatar PRIVATE ${FLAGOS_PRIVATE_DEFINITIONS}
            FLAGOS_ILUVATAR_CPU_MODULE="$<TARGET_FILE:ggml-cpu>")
        target_link_libraries(flagos-check-iluvatar PRIVATE ggml ${FLAGOS_PRIVATE_LIBRARIES} Threads::Threads)
        add_dependencies(flagos-check-iluvatar ggml-cpu flagos-provider-iluvatar)
    else()
        add_executable(flagos-check-iluvatar EXCLUDE_FROM_ALL providers/iluvatar/tests/check_iluvatar.cpp)
        target_link_libraries(flagos-check-iluvatar PRIVATE ggml ggml-flagos Threads::Threads)
    endif()
    target_include_directories(flagos-check-iluvatar PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_SRC_DIR}")
    include(providers/iluvatar/tests.cmake)
    list(APPEND FLAGOS_CHECK_TARGETS flagos-check-iluvatar)
    if (FLAGOS_ILUVATAR_USE_COREX OR FLAGOS_ILUVATAR_HOST_TEST_DEVICE)
        add_test(NAME flagos-check-iluvatar COMMAND flagos-check-iluvatar --expect-device)
    else()
        add_test(NAME flagos-check-iluvatar COMMAND flagos-check-iluvatar)
    endif()
    set_tests_properties(flagos-check-iluvatar PROPERTIES LABELS "flagos")
endif()

add_custom_target(flagos-checks DEPENDS ${FLAGOS_CHECK_TARGETS})

install(FILES
    ggml-flagos.h
    flagos-provider.h
    flagos-registry.h
    flagos-target.h
    DESTINATION include)
