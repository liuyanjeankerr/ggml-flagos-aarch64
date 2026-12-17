cmake_minimum_required(VERSION 3.18)
project("ggml-flagos" C CXX ASM)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# llama.cpp sets these directory-scoped without CACHE, so set them here for ggml-flagos/ as well
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(GGML_BACKEND_DL   "Build ggml backends as dynamically loaded modules" ON)

option(GGML_FLAGOS          "Build the FlagOS ggml backend" ON)
option(GGML_FLAGOS_SPACEMIT "Build the FlagOS SpacemiT K3 provider" ON)
option(GGML_FLAGOS_ILUVATAR "Build the FlagOS Iluvatar BI-V150 provider" OFF)
option(GGML_FLAGOS_CPU_AARCH64 "Build the FlagOS ARM CPU provider (Q4_0/Q8_0 i8mm batch products)" OFF)

# Enable stock llama.cpp tools, tests, and server when included as a subdirectory
option(LLAMA_BUILD_COMMON   "llama: build common utils library" ON)
option(LLAMA_BUILD_TESTS    "llama: build tests"                ON)
option(LLAMA_BUILD_TOOLS    "llama: build tools"                ON)
option(LLAMA_BUILD_SERVER   "llama: build server"               ON)
option(LLAMA_BUILD_EXAMPLES "llama: build examples"             OFF)
option(LLAMA_BUILD_APP      "llama: build unified app"          OFF)
option(LLAMA_BUILD_UI       "llama: build Llama Chat UI"        OFF)

# Default prebuilt web UI tag so tagless shallow submodule clones do not drift to 'latest'
set(FLAGOS_LLAMA_UI_VERSION "b13186" CACHE STRING "Default HF_UI_VERSION for llama-server prebuilt UI")
if (NOT DEFINED ENV{HF_UI_VERSION} AND NOT DEFINED ENV{HF_WEBUI_VERSION})
    set(ENV{HF_UI_VERSION} "${FLAGOS_LLAMA_UI_VERSION}")
endif()

set(FLAGOS_LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp"
    CACHE PATH "Path to the llama.cpp source tree")
if (NOT EXISTS "${FLAGOS_LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "llama.cpp not found at ${FLAGOS_LLAMA_CPP_DIR}; "
                        "run 'git submodule update --init' or set -DFLAGOS_LLAMA_CPP_DIR=<path>")
endif()

if (GGML_FLAGOS AND (NOT BUILD_SHARED_LIBS OR NOT GGML_BACKEND_DL))
    message(FATAL_ERROR "ggml-flagos out-of-tree build requires BUILD_SHARED_LIBS=ON and GGML_BACKEND_DL=ON")
endif()

enable_testing()

add_subdirectory("${FLAGOS_LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp")

if (GGML_FLAGOS)
    find_package(Threads REQUIRED)

    # Mirror directory-scoped definitions and flags that ggml/src/CMakeLists.txt applies to in-tree backends
    include("${FLAGOS_LLAMA_CPP_DIR}/ggml/cmake/common.cmake")

    if (DEFINED GGML_SCHED_MAX_COPIES)
        add_compile_definitions(GGML_SCHED_MAX_COPIES=${GGML_SCHED_MAX_COPIES})
    endif()

    if (CMAKE_SYSTEM_NAME MATCHES "Linux")
        add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
    endif()

    if (NOT MSVC)
        if (GGML_SANITIZE_THREAD)
            add_compile_options(-fsanitize=thread)
            link_libraries(-fsanitize=thread)
        endif()
        if (GGML_SANITIZE_ADDRESS)
            add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
            link_libraries(-fsanitize=address)
        endif()
        if (GGML_SANITIZE_UNDEFINED)
            add_compile_options(-fsanitize=undefined)
            link_libraries(-fsanitize=undefined)
        endif()
    endif()

    set(C_FLAGS   "")
    set(CXX_FLAGS "")
    if (GGML_FATAL_WARNINGS OR LLAMA_FATAL_WARNINGS)
        if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            add_compile_options(-Werror)
        elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            add_compile_options(/WX)
        endif()
    endif()

    if (GGML_ALL_WARNINGS)
        if (NOT MSVC)
            list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)
            list(APPEND C_FLAGS       -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                      -Werror=implicit-int -Werror=implicit-function-declaration)
            list(APPEND CXX_FLAGS     -Wmissing-declarations -Wmissing-noreturn)

            list(APPEND C_FLAGS   ${WARNING_FLAGS})
            list(APPEND CXX_FLAGS ${WARNING_FLAGS})

            ggml_get_flags(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})

            add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS};${GF_C_FLAGS}>"
                                "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS};${GF_CXX_FLAGS}>")
        endif()
    endif()

    if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD|FreeBSD")
        add_compile_definitions(_XOPEN_SOURCE=700)
    elseif (NOT CMAKE_SYSTEM_NAME MATCHES "AIX")
        add_compile_definitions(_XOPEN_SOURCE=600)
    endif()
    if (CMAKE_SYSTEM_NAME MATCHES "Linux" OR CMAKE_SYSTEM_NAME MATCHES "Android")
        add_compile_definitions(_GNU_SOURCE)
    endif()
    if (CMAKE_SYSTEM_NAME MATCHES "Darwin|iOS|tvOS|DragonFly")
        add_compile_definitions(_DARWIN_C_SOURCE)
    endif()
    if (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
        add_compile_definitions(__BSD_VISIBLE)
    endif()
    if (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
        add_compile_definitions(_NETBSD_SOURCE)
    endif()
    if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
        add_compile_definitions(_BSD_SOURCE)
    endif()

    # ggml_add_backend_library reads directory-scoped GGML_VERSION / GGML_VERSION_MAJOR
    get_target_property(GGML_VERSION       ggml-base VERSION)
    get_target_property(GGML_VERSION_MAJOR ggml-base SOVERSION)
    if (NOT GGML_VERSION)
        set(GGML_VERSION "0.0.0")
    endif()
    if (NOT GGML_VERSION_MAJOR)
        set(GGML_VERSION_MAJOR "0")
    endif()

    set(GGML_SRC_DIR     "${FLAGOS_LLAMA_CPP_DIR}/ggml/src")
    set(GGML_INCLUDE_DIR "${FLAGOS_LLAMA_CPP_DIR}/ggml/include")

    add_subdirectory(ggml-flagos)

    if (GGML_FLAGOS_CPU_AARCH64)
        # prefill client for FlagMega (ctypes), on llama.cpp's public API
        add_library(flagos-fm-llama SHARED ggml-flagos/providers/cpu-aarch64/bridge/fm-llama-client.cpp)
        target_link_libraries(flagos-fm-llama PRIVATE llama ggml ${CMAKE_DL_LIBS})
    endif()
endif()
