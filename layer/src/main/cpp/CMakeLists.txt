cmake_minimum_required(VERSION 3.20)
project(vulkan_fix LANGUAGES C CXX)

option(VULKAN_FIX_BUILD_DRIVER_POST "Build the standalone device driver POST" OFF)
if(VULKAN_FIX_BUILD_DRIVER_POST)
    add_subdirectory(diagnostics)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if(NOT DEFINED PROJECT_VERSION_NAME)
    set(PROJECT_VERSION_NAME "1.0")
endif()
if(NOT DEFINED PROJECT_VERSION_CODE)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-list --count HEAD
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            OUTPUT_VARIABLE GIT_COMMIT_COUNT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(GIT_COMMIT_COUNT MATCHES "^[0-9]+$")
            set(PROJECT_VERSION_CODE "${GIT_COMMIT_COUNT}")
        else()
            set(PROJECT_VERSION_CODE "1")
        endif()
    else()
        set(PROJECT_VERSION_CODE "1")
    endif()
endif()

add_compile_definitions(
    PROJECT_VERSION_NAME="${PROJECT_VERSION_NAME}"
    PROJECT_VERSION_CODE="${PROJECT_VERSION_CODE}"
)

# Vulkan-Headers submodule
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../../Vulkan-Headers ${CMAKE_CURRENT_BINARY_DIR}/Vulkan-Headers EXCLUDE_FROM_ALL)

# SPIRV-Tools: SPIR-V parsing/validation/rewriting for the shader downgrade pass.
# Both SPIRV-Tools and SPIRV-Headers are pinned submodules at the repository root.
set(VKFIX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../")
set(SPIRV_TOOLS_DIR "${VKFIX_ROOT}SPIRV-Tools")
set(SPIRV_HEADERS_DIR "${VKFIX_ROOT}SPIRV-Headers")

if(NOT EXISTS "${SPIRV_TOOLS_DIR}/CMakeLists.txt" OR NOT EXISTS "${SPIRV_HEADERS_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "SPIRV-Tools / SPIRV-Headers submodules are missing.\n"
        "Run: git submodule update --init --recursive")
endif()

set(SPIRV-Headers_SOURCE_DIR "${SPIRV_HEADERS_DIR}" CACHE PATH "SPIRV-Headers for SPIRV-Tools" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build SPIRV-Tools' validator and optimizer in their own build tree.
#
# Upstream always creates a SPIRV-Tools-shared target, and AGP builds every
# library/executable target it finds in the CMake project - which doubles the
# compile time and exhausted memory when the four ABIs were built in parallel.
# ExternalProject keeps SPIRV-Tools' targets out of AGP's target list and lets
# us request only the validator and optimizer static libraries.
# Keep the SPIRV-Tools build tree outside the AGP-hashed .cxx directory. A
# CMake/AGP configuration change creates a new .cxx hash directory; without this
# cache the validator would be recompiled from scratch (several minutes per ABI).
# Separate compiler/NDK and API levels so a toolchain upgrade cannot reuse
# objects compiled against another libc++ or Android platform.
if(ANDROID_NDK_REVISION)
    set(VKFIX_SPIRV_TOOLCHAIN "ndk-${ANDROID_NDK_REVISION}")
else()
    set(VKFIX_SPIRV_TOOLCHAIN "${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}")
endif()
# Bump v2 when the common dependency build flags change.
set(VKFIX_SPIRV_CACHE_ROOT
    "${VKFIX_ROOT}.cxx-spirv-tools/v2/${VKFIX_SPIRV_TOOLCHAIN}/${ANDROID_PLATFORM}")
set(SPIRV_TOOLS_BUILD_DIR
    "${VKFIX_SPIRV_CACHE_ROOT}/${ANDROID_ABI}-${CMAKE_BUILD_TYPE}")
set(SPIRV_TOOLS_STATIC_LIB "${SPIRV_TOOLS_BUILD_DIR}/source/libSPIRV-Tools.a")
set(SPIRV_TOOLS_OPT_LIB "${SPIRV_TOOLS_BUILD_DIR}/source/opt/libSPIRV-Tools-opt.a")

include(ExternalProject)

set(SPIRV_TOOLS_CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DANDROID_ABI=${ANDROID_ABI}
    -DANDROID_STL=c++_static
    -DSPIRV_SKIP_TESTS=ON
    -DSPIRV_SKIP_EXECUTABLES=ON
    -DSPIRV_TOOLS_BUILD_STATIC=ON
    -DSPIRV_WERROR=OFF
    "-DSPIRV-Headers_SOURCE_DIR=${SPIRV_HEADERS_DIR}"
    # Function sections let the linker drop unused validation rules and
    # optimizer passes in size-oriented release builds.
    "-DCMAKE_CXX_FLAGS_RELEASE=-Os -DNDEBUG -ffunction-sections -fdata-sections"
    "-DCMAKE_C_FLAGS_RELEASE=-Os -DNDEBUG -ffunction-sections -fdata-sections"
    "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-Os -g -DNDEBUG -ffunction-sections -fdata-sections"
    "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-Os -g -DNDEBUG -ffunction-sections -fdata-sections"
)
if(CMAKE_TOOLCHAIN_FILE)
    list(APPEND SPIRV_TOOLS_CMAKE_ARGS "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
endif()
if(ANDROID_PLATFORM)
    list(APPEND SPIRV_TOOLS_CMAKE_ARGS "-DANDROID_PLATFORM=${ANDROID_PLATFORM}")
endif()
if(DEFINED ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES)
    list(APPEND SPIRV_TOOLS_CMAKE_ARGS
        "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=${ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES}")
endif()
if(CMAKE_MAKE_PROGRAM)
    list(APPEND SPIRV_TOOLS_CMAKE_ARGS "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()

ExternalProject_Add(spirv_tools_external
    SOURCE_DIR "${SPIRV_TOOLS_DIR}"
    BINARY_DIR "${SPIRV_TOOLS_BUILD_DIR}"
    CMAKE_ARGS ${SPIRV_TOOLS_CMAKE_ARGS}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target SPIRV-Tools-static SPIRV-Tools-opt --parallel 4
    INSTALL_COMMAND ""
    UPDATE_COMMAND ""
    BUILD_BYPRODUCTS "${SPIRV_TOOLS_STATIC_LIB}" "${SPIRV_TOOLS_OPT_LIB}"
)

add_library(SPIRV-Tools-static STATIC IMPORTED GLOBAL)
set_target_properties(SPIRV-Tools-static PROPERTIES
    IMPORTED_LOCATION "${SPIRV_TOOLS_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${SPIRV_TOOLS_DIR}/include;${SPIRV_HEADERS_DIR}/include"
)
add_dependencies(SPIRV-Tools-static spirv_tools_external)
add_library(SPIRV-Tools-opt STATIC IMPORTED GLOBAL)
set_target_properties(SPIRV-Tools-opt PROPERTIES
    IMPORTED_LOCATION "${SPIRV_TOOLS_OPT_LIB}"
    INTERFACE_LINK_LIBRARIES SPIRV-Tools-static
    INTERFACE_INCLUDE_DIRECTORIES "${SPIRV_TOOLS_DIR}/include;${SPIRV_HEADERS_DIR}/include"
)
add_dependencies(SPIRV-Tools-opt spirv_tools_external)

# Automatically discover all core and module sources
file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS core/*.cpp)
# The compatibility runner provides its own driver loader.
set(DRIVER_LOADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/core/driver_loader.cpp")
list(REMOVE_ITEM CORE_SOURCES "${DRIVER_LOADER_SOURCE}")
file(GLOB_RECURSE FRONTEND_SOURCES CONFIGURE_DEPENDS frontend/*.cpp)
file(GLOB_RECURSE BACKEND_SOURCES CONFIGURE_DEPENDS backend/*.cpp)
file(GLOB_RECURSE STATE_SOURCES CONFIGURE_DEPENDS state/*.cpp)
file(GLOB_RECURSE POLICY_SOURCES CONFIGURE_DEPENDS policy/*.cpp)
file(GLOB_RECURSE RUNTIME_SOURCES CONFIGURE_DEPENDS runtime/*.cpp)
file(GLOB_RECURSE MODULE_SOURCES CONFIGURE_DEPENDS modules/*.cpp)
file(GLOB_RECURSE SHADER_SOURCES CONFIGURE_DEPENDS shader/*.cpp)

add_library(vulkanfix_pipe STATIC pipe/command_replay.cpp)
target_link_libraries(vulkanfix_pipe PUBLIC Vulkan::Headers)
set_target_properties(vulkanfix_pipe PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(vulkanfix_backend STATIC ${BACKEND_SOURCES})
target_include_directories(vulkanfix_backend PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vulkanfix_backend PUBLIC Vulkan::Headers)
set_target_properties(vulkanfix_backend PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_library(vulkanfix_state STATIC ${STATE_SOURCES})
target_include_directories(vulkanfix_state PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vulkanfix_state PUBLIC Vulkan::Headers)
set_target_properties(vulkanfix_state PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_library(vulkanfix_policy STATIC ${POLICY_SOURCES})
target_include_directories(vulkanfix_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(vulkanfix_policy PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
find_library(LOG_LIB log)
add_library(vulkanfix_shader STATIC ${SHADER_SOURCES})
target_include_directories(vulkanfix_shader PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vulkanfix_shader PRIVATE Vulkan::Headers SPIRV-Tools-opt ${LOG_LIB})
set_target_properties(vulkanfix_shader PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(vulkanfix_runtime STATIC ${RUNTIME_SOURCES})
target_include_directories(vulkanfix_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vulkanfix_runtime PUBLIC vulkanfix_backend vulkanfix_state vulkanfix_policy Vulkan::Headers PRIVATE vulkanfix_shader)
set_target_properties(vulkanfix_runtime PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# Include every public entry object in the renderer, including symbols only
# reached through dlsym. No separate front-end library is shipped in the APK.
add_library(vulkanfix_frontend OBJECT ${FRONTEND_SOURCES})
target_include_directories(vulkanfix_frontend PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vulkanfix_frontend PRIVATE Vulkan::Headers)
set_target_properties(vulkanfix_frontend PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# Each module registers its factory at load time, including modules without
# another referenced symbol. Link the object files into both final consumers.
add_library(vulkanfix_modules OBJECT ${MODULE_SOURCES})
target_include_directories(vulkanfix_modules PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/core ${SPIRV_HEADERS_DIR}/include)
target_link_libraries(vulkanfix_modules PRIVATE Vulkan::Headers)
set_target_properties(vulkanfix_modules PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(vulkanfix_core OBJECT ${CORE_SOURCES})
target_include_directories(vulkanfix_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/core)
target_link_libraries(vulkanfix_core PRIVATE Vulkan::Headers SPIRV-Tools-opt)
set_target_properties(vulkanfix_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(vulkan_fix SHARED
    $<TARGET_OBJECTS:vulkanfix_frontend>
    $<TARGET_OBJECTS:vulkanfix_core>
    $<TARGET_OBJECTS:vulkanfix_modules>
    ${DRIVER_LOADER_SOURCE}
    vulkan_entry.cpp
    egl_stubs.c
)

# Ensure Vulkan-Headers include directory comes BEFORE NDK system Vulkan headers
target_include_directories(vulkan_fix BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../Vulkan-Headers/include
)

target_include_directories(vulkan_fix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/modules
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/vulkan_1_0
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/vulkan_1_1
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/vulkan_1_2
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/vulkan_1_3
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/vulkan_1_4
    ${SPIRV_HEADERS_DIR}/include
)

find_library(ANDROID_LIB android)

target_link_libraries(vulkan_fix PRIVATE
    vulkanfix_pipe
    vulkanfix_backend
    vulkanfix_state
    vulkanfix_runtime
    vulkanfix_shader
    Vulkan::Headers
    SPIRV-Tools-opt
    SPIRV-Tools-static
    ${LOG_LIB}
    ${ANDROID_LIB}
    dl
)

set_target_properties(vulkan_fix PROPERTIES
    OUTPUT_NAME vulkanfix
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# AGP uses RelWithDebInfo for assembleRelease by default.
set(VKFIX_RELEASE_CONFIG "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>")
foreach(target vulkanfix_pipe vulkanfix_core vulkanfix_frontend vulkanfix_modules vulkanfix_backend vulkanfix_state vulkanfix_policy vulkanfix_shader vulkanfix_runtime vulkan_fix)
    target_compile_options(${target} PRIVATE
        $<${VKFIX_RELEASE_CONFIG}:-O3 -fomit-frame-pointer -ffunction-sections -fdata-sections -flto=thin>)
endforeach()

target_link_options(vulkan_fix PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,-z,common-page-size=16384
    -Wl,--gc-sections
    # Keep optimizer internals private so unused passes can be discarded.
    -Wl,--exclude-libs,libSPIRV-Tools-opt.a:libSPIRV-Tools.a
    $<${VKFIX_RELEASE_CONFIG}:
        -flto=thin
        -Wl,--icf=safe
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/vulkan_fix.map"
    >
    $<$<CONFIG:Release>:-Wl,-Bsymbolic>
)
set_property(TARGET vulkan_fix APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan_fix.map")

# Standalone Test Runner for Verification and RenderDoc Capture
add_executable(vulkan_fix_test
    tests/vulkan_fix_test.cpp
)

target_include_directories(vulkan_fix_test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../Vulkan-Headers/include
)

target_link_libraries(vulkan_fix_test PRIVATE
    vulkan_fix
    ${LOG_LIB}
    dl
    vulkan
)

# Device-run validation of the SPIR-V compute shader used by the
# drawIndirectCount expansion. Not packaged into the APK.
add_executable(indirect_expander_test
    tests/indirect_expander_test.cpp
)
target_include_directories(indirect_expander_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../Vulkan-Headers/include
)
target_link_libraries(indirect_expander_test PRIVATE
    SPIRV-Tools-static
    ${LOG_LIB}
    vulkan
)

# Cache reuse check: the SPIRV-Tools tree above is intentionally stable across AGP .cxx hashes.

# Opt-in: AGP explicitly builds executable targets even with EXCLUDE_FROM_ALL.
option(VULKAN_FIX_BUILD_REGRESSION_TESTS "Build mock-driver regression runner" OFF)
if(VULKAN_FIX_BUILD_REGRESSION_TESTS)
    add_executable(pipeline_cache_manager_test EXCLUDE_FROM_ALL
        tests/pipeline_cache_manager_test.cpp runtime/pipeline_cache_manager.cpp backend/pipeline_cache_dispatch.cpp)
    target_include_directories(pipeline_cache_manager_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(pipeline_cache_manager_test PRIVATE Vulkan::Headers ${LOG_LIB})
    option(VULKAN_FIX_SANITIZE_TESTS "Instrument CPU regression tests with a sanitizer" OFF)
    set(VULKAN_FIX_TEST_SANITIZER "address" CACHE STRING "CPU test sanitizer: address or undefined")
    set_property(CACHE VULKAN_FIX_TEST_SANITIZER PROPERTY STRINGS address undefined)
    function(vkfix_sanitize_test target)
      if(VULKAN_FIX_SANITIZE_TESTS)
        if(NOT VULKAN_FIX_TEST_SANITIZER MATCHES "^(address|undefined)$")
            message(FATAL_ERROR "VULKAN_FIX_TEST_SANITIZER must be address or undefined")
        endif()
        # Test ASan separately. Link UBSan statically below to avoid Android's
        # shared-runtime RTTI/vptr mismatch (android/ndk#2065).
        target_compile_options(${target} PRIVATE
            "-fsanitize=${VULKAN_FIX_TEST_SANITIZER}" -fno-sanitize-recover=all -fno-omit-frame-pointer -O1)
        target_link_options(${target} PRIVATE "-fsanitize=${VULKAN_FIX_TEST_SANITIZER}")
        if(VULKAN_FIX_TEST_SANITIZER STREQUAL "undefined")
            # Keep the vptr check enabled, with one C++ ABI implementation.
            target_link_options(${target} PRIVATE -static-libsan)
        endif()
      endif()
    endfunction()
    vkfix_sanitize_test(pipeline_cache_manager_test)
    add_executable(logger_regression_test EXCLUDE_FROM_ALL
        tests/logger_regression_test.cpp tests/logger_regression_peer.cpp)
    target_include_directories(logger_regression_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(logger_regression_test PRIVATE Vulkan::Headers ${LOG_LIB})
    target_link_options(logger_regression_test PRIVATE -Wl,--wrap=fopen)
    vkfix_sanitize_test(logger_regression_test)
    add_executable(descriptor_update_template_test EXCLUDE_FROM_ALL
        tests/descriptor_update_template_test.cpp modules/vulkan_1_1/descriptor_update_template.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(descriptor_update_template_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(descriptor_update_template_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(descriptor_update_template_test)
    add_executable(device_native_cache_test EXCLUDE_FROM_ALL tests/device_native_cache_test.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(device_native_cache_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(device_native_cache_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(device_native_cache_test)
    add_executable(native_vulkan_backend_test EXCLUDE_FROM_ALL tests/native_vulkan_backend_test.cpp ${BACKEND_SOURCES})
    target_include_directories(native_vulkan_backend_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(native_vulkan_backend_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(native_vulkan_backend_test)
    add_executable(device_address_runtime_test EXCLUDE_FROM_ALL tests/device_address_runtime_cases.cpp runtime/device_addresses.cpp)
    target_compile_definitions(device_address_runtime_test PRIVATE VKFIX_ADDRESS_STANDALONE=1)
    target_include_directories(device_address_runtime_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(device_address_runtime_test PRIVATE Vulkan::Headers)
    add_executable(execution_state_test EXCLUDE_FROM_ALL tests/execution_state_test.cpp ${STATE_SOURCES})
    target_include_directories(execution_state_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(execution_state_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(execution_state_test)
    add_executable(device_state_test EXCLUDE_FROM_ALL tests/device_state_test.cpp ${STATE_SOURCES})
    target_include_directories(device_state_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(device_state_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(device_state_test)
    add_executable(driver_repair_policy_test EXCLUDE_FROM_ALL tests/driver_repair_policy_test.cpp ${POLICY_SOURCES} runtime/device_repairs.cpp)
    target_include_directories(driver_repair_policy_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(driver_repair_policy_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(driver_repair_policy_test)
    add_executable(vertex_input_snapshot_test EXCLUDE_FROM_ALL tests/vertex_input_snapshot_test.cpp)
    target_include_directories(vertex_input_snapshot_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(vertex_input_snapshot_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(vertex_input_snapshot_test)
    set(VKFIX_BOUNDS_SPIRV_TARGET SPIRV-Tools-static)
    set(VKFIX_TEST_SPIRV_OPT_TARGET SPIRV-Tools-opt)
    if(VULKAN_FIX_SANITIZE_TESTS)
        # Keep STL instantiations and RTTI consistent across the test and its
        # validator dependency. Production SPIRV-Tools remains unchanged.
        set(VKFIX_TEST_SPIRV_DIR
            "${VKFIX_SPIRV_CACHE_ROOT}/tests/${ANDROID_ABI}-${CMAKE_BUILD_TYPE}-${VULKAN_FIX_TEST_SANITIZER}")
        ExternalProject_Add(spirv_tools_sanitized_test_external
            EXCLUDE_FROM_ALL TRUE
            SOURCE_DIR "${SPIRV_TOOLS_DIR}"
            BINARY_DIR "${VKFIX_TEST_SPIRV_DIR}"
            CMAKE_ARGS ${SPIRV_TOOLS_CMAKE_ARGS} -DENABLE_RTTI=ON
                "-DCMAKE_CXX_FLAGS=-O1 -g -fsanitize=${VULKAN_FIX_TEST_SANITIZER} -fno-omit-frame-pointer"
                "-DCMAKE_C_FLAGS=-O1 -g -fsanitize=${VULKAN_FIX_TEST_SANITIZER} -fno-omit-frame-pointer"
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target SPIRV-Tools-static --parallel 4
            INSTALL_COMMAND "" UPDATE_COMMAND ""
            BUILD_BYPRODUCTS "${VKFIX_TEST_SPIRV_DIR}/source/libSPIRV-Tools.a")
        add_library(vkfix_test_spirv STATIC IMPORTED)
        set_target_properties(vkfix_test_spirv PROPERTIES
            IMPORTED_LOCATION "${VKFIX_TEST_SPIRV_DIR}/source/libSPIRV-Tools.a"
            INTERFACE_INCLUDE_DIRECTORIES "${SPIRV_TOOLS_DIR}/include;${SPIRV_HEADERS_DIR}/include")
        add_dependencies(vkfix_test_spirv spirv_tools_sanitized_test_external)
        set(VKFIX_BOUNDS_SPIRV_TARGET vkfix_test_spirv)
        # The full manager regression also runs the optimizer. Build it only
        # when requested, against the same instrumented STL/RTTI as the parser.
        ExternalProject_Add(spirv_tools_sanitized_opt_test_external
            EXCLUDE_FROM_ALL TRUE
            SOURCE_DIR "${SPIRV_TOOLS_DIR}"
            BINARY_DIR "${VKFIX_TEST_SPIRV_DIR}"
            DEPENDS spirv_tools_sanitized_test_external
            CONFIGURE_COMMAND ""
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target SPIRV-Tools-opt --parallel 2
            INSTALL_COMMAND "" UPDATE_COMMAND ""
            BUILD_BYPRODUCTS "${VKFIX_TEST_SPIRV_DIR}/source/opt/libSPIRV-Tools-opt.a")
        add_library(vkfix_test_spirv_opt STATIC IMPORTED)
        set_target_properties(vkfix_test_spirv_opt PROPERTIES
            IMPORTED_LOCATION "${VKFIX_TEST_SPIRV_DIR}/source/opt/libSPIRV-Tools-opt.a")
        add_dependencies(vkfix_test_spirv_opt spirv_tools_sanitized_opt_test_external)
        set(VKFIX_TEST_SPIRV_OPT_TARGET vkfix_test_spirv_opt)
    endif()
    add_executable(vertex_input_bounds_test EXCLUDE_FROM_ALL
        tests/vertex_input_bounds_test.cpp shader/vertex_store_lowering.cpp)
    target_include_directories(vertex_input_bounds_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(vertex_input_bounds_test PRIVATE Vulkan::Headers ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(vertex_input_bounds_test)
    add_executable(sampler_alias_dedup_test EXCLUDE_FROM_ALL
        tests/sampler_alias_dedup_test.cpp shader/sampler_alias_dedup.cpp)
    target_include_directories(sampler_alias_dedup_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(sampler_alias_dedup_test PRIVATE Vulkan::Headers ${VKFIX_BOUNDS_SPIRV_TARGET})
    vkfix_sanitize_test(sampler_alias_dedup_test)
    add_executable(storage_image_swizzle_test EXCLUDE_FROM_ALL tests/storage_image_swizzle_test.cpp shader/storage_image_swizzle.cpp)
    target_include_directories(storage_image_swizzle_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(storage_image_swizzle_test PRIVATE SPIRV-Tools-opt)
    vkfix_sanitize_test(storage_image_swizzle_test)
    add_executable(storage_image_format_alias_gpu_test EXCLUDE_FROM_ALL tests/storage_image_format_alias_gpu_test.cpp
        core/linear_image_aliases.cpp shader/storage_image_swizzle.cpp)
    target_include_directories(storage_image_format_alias_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(storage_image_format_alias_gpu_test PRIVATE Vulkan::Headers SPIRV-Tools-opt dl)
    add_executable(sampler_alias_dedup_gpu_test EXCLUDE_FROM_ALL tests/sampler_alias_dedup_gpu_test.cpp)
    target_include_directories(sampler_alias_dedup_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(sampler_alias_dedup_gpu_test PRIVATE vulkan_fix Vulkan::Headers SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    add_executable(uniform_member_pruning_test EXCLUDE_FROM_ALL
        tests/uniform_member_pruning_test.cpp shader/uniform_member_pruning.cpp)
    target_include_directories(uniform_member_pruning_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(uniform_member_pruning_test PRIVATE Vulkan::Headers SPIRV-Tools-opt)
    add_executable(uniform_member_pruning_gpu_test EXCLUDE_FROM_ALL tests/uniform_member_pruning_gpu_test.cpp)
    target_include_directories(uniform_member_pruning_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(uniform_member_pruning_gpu_test PRIVATE vulkan_fix Vulkan::Headers SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    add_executable(mali_tiler_gpu_test EXCLUDE_FROM_ALL tests/mali_tiler_gpu_test.cpp)
    target_include_directories(mali_tiler_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(mali_tiler_gpu_test PRIVATE vulkan_fix Vulkan::Headers SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    add_executable(renderdoc_manager_test EXCLUDE_FROM_ALL tests/renderdoc_manager_test.cpp core/renderdoc_manager.cpp)
    target_include_directories(renderdoc_manager_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/core)
    target_link_libraries(renderdoc_manager_test PRIVATE Vulkan::Headers ${LOG_LIB} dl)
    add_executable(extension_dependencies_test EXCLUDE_FROM_ALL
        tests/extension_dependencies_test.cpp core/extension_dependencies.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(extension_dependencies_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(extension_dependencies_test PRIVATE Vulkan::Headers)
    add_library(extension_dependencies_driver SHARED EXCLUDE_FROM_ALL tests/extension_dependencies_driver.cpp)
    target_link_libraries(extension_dependencies_driver PRIVATE Vulkan::Headers)
    target_link_options(extension_dependencies_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_executable(extension_dependencies_integration_test EXCLUDE_FROM_ALL tests/extension_dependencies_integration_test.cpp)
    target_link_libraries(extension_dependencies_integration_test PRIVATE Vulkan::Headers dl)
    add_library(core11_query_driver SHARED EXCLUDE_FROM_ALL tests/core11_query_driver.cpp)
    target_link_libraries(core11_query_driver PRIVATE Vulkan::Headers dl)
    target_link_options(core11_query_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_executable(core11_queries_integration_test EXCLUDE_FROM_ALL tests/core11_queries_integration_test.cpp)
    target_link_libraries(core11_queries_integration_test PRIVATE Vulkan::Headers dl)
    vkfix_sanitize_test(core11_queries_integration_test)
    add_executable(proc_address_integration_test EXCLUDE_FROM_ALL tests/proc_address_integration_test.cpp)
    target_link_libraries(proc_address_integration_test PRIVATE Vulkan::Headers dl)
    add_executable(public_proc_state_test EXCLUDE_FROM_ALL tests/public_proc_state_test.cpp
        core/public_proc_state.cpp core/extension_dependencies.cpp)
    target_include_directories(public_proc_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(public_proc_state_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(public_proc_state_test)
    add_executable(descriptor_layout_query_test EXCLUDE_FROM_ALL tests/descriptor_layout_query_test.cpp core/descriptor_layout_query.cpp)
    target_include_directories(descriptor_layout_query_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(descriptor_layout_query_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(descriptor_layout_query_test)
    add_executable(feature_request_validation_test EXCLUDE_FROM_ALL tests/feature_request_validation_test.cpp core/feature_request_validation.cpp)
    target_include_directories(feature_request_validation_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(feature_request_validation_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(feature_request_validation_test)
    add_executable(validation_driver_test EXCLUDE_FROM_ALL tests/validation_driver_test.cpp)
    target_link_libraries(validation_driver_test PRIVATE Vulkan::Headers dl)
    add_executable(push_descriptor_gpu_test EXCLUDE_FROM_ALL tests/push_descriptor_gpu_test.cpp)
    target_include_directories(push_descriptor_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(push_descriptor_gpu_test PRIVATE vulkan_fix Vulkan::Headers SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    add_executable(barrier_optimizer_test EXCLUDE_FROM_ALL
        tests/barrier_optimizer_test.cpp core/tbdr_barrier_optimizer.cpp)
    target_include_directories(barrier_optimizer_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(barrier_optimizer_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(barrier_optimizer_test)
    add_executable(timeline_scheduler_test EXCLUDE_FROM_ALL
        tests/timeline_scheduler_test.cpp core/timeline_scheduler.cpp core/input_pnext_copy.cpp
        backend/timeline_dispatch.cpp)
    target_include_directories(timeline_scheduler_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(timeline_scheduler_test PRIVATE Vulkan::Headers ${LOG_LIB})
    add_executable(timeline_gpu_test EXCLUDE_FROM_ALL tests/timeline_gpu_test.cpp)
    target_include_directories(timeline_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(timeline_gpu_test PRIVATE vulkan_fix Vulkan::Headers ${LOG_LIB} vulkan dl)
    add_executable(subgroup_broadcast_test EXCLUDE_FROM_ALL
        tests/subgroup_broadcast_test.cpp shader/subgroup_broadcast_lowering.cpp shader/shader_rewriter.cpp shader/storage_buffer_lowering.cpp)
    target_include_directories(subgroup_broadcast_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(subgroup_broadcast_test PRIVATE Vulkan::Headers SPIRV-Tools-opt ${LOG_LIB})
    add_executable(subgroup_basic_test EXCLUDE_FROM_ALL tests/subgroup_basic_test.cpp
        shader/subgroup_basic_lowering.cpp shader/shader_rewriter.cpp shader/storage_buffer_lowering.cpp)
    target_include_directories(subgroup_basic_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(subgroup_basic_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(subgroup_basic_test)
    add_executable(subgroup_basic_gpu_test EXCLUDE_FROM_ALL tests/subgroup_basic_gpu_test.cpp)
    target_include_directories(subgroup_basic_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(subgroup_basic_gpu_test PRIVATE Vulkan::Headers SPIRV-Tools-static dl)
    add_executable(viewport_rewrite_test EXCLUDE_FROM_ALL
        tests/viewport_rewrite_test.cpp)
    target_include_directories(viewport_rewrite_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(viewport_rewrite_test PRIVATE vulkanfix_shader Vulkan::Headers SPIRV-Tools-static ${LOG_LIB})
    add_executable(dispatch_base_gpu_test EXCLUDE_FROM_ALL tests/dispatch_base_gpu_test.cpp)
    add_executable(storage_buffer_lowering_test EXCLUDE_FROM_ALL
        tests/storage_buffer_lowering_test.cpp shader/storage_buffer_lowering.cpp shader/shader_rewriter.cpp
        shader/specialize_constants.cpp shader/constant_input_lowering.cpp
        core/specialized_shader_stages.cpp core/shader_module_cache.cpp)
    target_include_directories(storage_buffer_lowering_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(storage_buffer_lowering_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(storage_buffer_lowering_test)
    add_executable(relaxed_block_layout_test EXCLUDE_FROM_ALL tests/relaxed_block_layout_test.cpp
        shader/relaxed_block_layout.cpp shader/shader_rewriter.cpp shader/storage_buffer_lowering.cpp)
    target_include_directories(relaxed_block_layout_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(relaxed_block_layout_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(relaxed_block_layout_test)
    add_executable(multiview_attachments_test EXCLUDE_FROM_ALL tests/multiview_attachments_test.cpp
        core/multiview_attachments.cpp core/linear_image_aliases.cpp core/multiview_render_pass.cpp core/layout_compat.cpp)
    target_include_directories(multiview_attachments_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(multiview_attachments_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(multiview_attachments_test)
    add_executable(image_type_copy_test EXCLUDE_FROM_ALL tests/image_type_copy_test.cpp
        core/image_type_copy.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp core/multiview_render_pass.cpp
        core/layout_compat.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(image_type_copy_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(image_type_copy_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(image_type_copy_test)
    add_executable(volume_attachment_test EXCLUDE_FROM_ALL tests/volume_attachment_test.cpp
        core/volume_attachment.cpp core/image_type_copy.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp
        core/multiview_render_pass.cpp core/layout_compat.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(volume_attachment_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(volume_attachment_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(volume_attachment_test)
    add_executable(driver_probe_cache_test EXCLUDE_FROM_ALL tests/driver_probe_cache_test.cpp core/driver_probe_cache.cpp core/driver_trust.cpp)
    target_include_directories(driver_probe_cache_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(driver_probe_cache_test PRIVATE vulkanfix_policy Vulkan::Headers ${LOG_LIB} dl)
    vkfix_sanitize_test(driver_probe_cache_test)
    add_executable(linear_image_aliases_test EXCLUDE_FROM_ALL tests/linear_image_aliases_test.cpp core/linear_image_aliases.cpp)
    target_include_directories(linear_image_aliases_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(linear_image_aliases_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(linear_image_aliases_test)
    add_executable(image_usage_alias_gpu_test EXCLUDE_FROM_ALL tests/image_usage_alias_gpu_test.cpp core/linear_image_aliases.cpp)
    target_include_directories(image_usage_alias_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(image_usage_alias_gpu_test PRIVATE Vulkan::Headers ${VKFIX_BOUNDS_SPIRV_TARGET} dl)
    add_executable(volume_attachment_gpu_test EXCLUDE_FROM_ALL tests/volume_attachment_gpu_test.cpp
        core/volume_attachment.cpp core/image_type_copy.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp
        core/multiview_render_pass.cpp core/layout_compat.cpp core/native_instance_state.cpp state/instance_state.cpp
        core/multiview_commands.cpp pipe/command_replay.cpp core/multiview_descriptors.cpp core/multiview_pipeline_layouts.cpp)
    target_include_directories(volume_attachment_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(volume_attachment_gpu_test PRIVATE Vulkan::Headers ${LOG_LIB} dl)
    add_executable(multiview_descriptors_test EXCLUDE_FROM_ALL tests/multiview_descriptors_test.cpp
        core/multiview_descriptors.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp core/multiview_render_pass.cpp core/layout_compat.cpp
        core/multiview_commands.cpp pipe/command_replay.cpp core/multiview_pipeline_layouts.cpp)
    target_include_directories(multiview_descriptors_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(multiview_descriptors_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(multiview_descriptors_test)
    add_executable(multiview_barrier_gpu_test EXCLUDE_FROM_ALL tests/multiview_barrier_gpu_test.cpp
        core/multiview_descriptors.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp core/multiview_render_pass.cpp core/layout_compat.cpp
        core/multiview_commands.cpp pipe/command_replay.cpp core/multiview_pipeline_layouts.cpp)
    target_include_directories(multiview_barrier_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(multiview_barrier_gpu_test PRIVATE Vulkan::Headers ${LOG_LIB} dl)
    add_executable(multiview_draw_gpu_test EXCLUDE_FROM_ALL tests/multiview_draw_gpu_test.cpp
        core/multiview_descriptors.cpp core/multiview_attachments.cpp core/linear_image_aliases.cpp core/multiview_render_pass.cpp core/layout_compat.cpp
        core/multiview_commands.cpp pipe/command_replay.cpp core/multiview_pipeline_layouts.cpp core/multiview_pipelines.cpp
        core/specialized_shader_stages.cpp core/shader_module_cache.cpp shader/constant_input_lowering.cpp shader/specialize_constants.cpp)
    target_include_directories(multiview_draw_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(multiview_draw_gpu_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB} dl)
    foreach(replay_test multiview_descriptors_test multiview_barrier_gpu_test multiview_draw_gpu_test)
        target_sources(${replay_test} PRIVATE core/volume_attachment.cpp core/image_type_copy.cpp core/native_instance_state.cpp state/instance_state.cpp)
    endforeach()
    add_executable(shader_module_lifetime_test EXCLUDE_FROM_ALL tests/shader_module_lifetime_test.cpp
        core/specialized_shader_stages.cpp core/shader_module_cache.cpp
        shader/constant_input_lowering.cpp shader/specialize_constants.cpp)
    target_include_directories(shader_module_lifetime_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(shader_module_lifetime_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(shader_module_lifetime_test)
    foreach(stage_test storage_buffer_lowering_test multiview_draw_gpu_test shader_module_lifetime_test)
        target_sources(${stage_test} PRIVATE core/input_pnext_copy.cpp)
    endforeach()
    add_executable(singleton_device_group_test EXCLUDE_FROM_ALL tests/singleton_device_group_test.cpp
        core/singleton_device_group.cpp core/input_pnext_copy.cpp)
    target_include_directories(singleton_device_group_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(singleton_device_group_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(singleton_device_group_test)
    add_executable(device_group_routes_test EXCLUDE_FROM_ALL tests/device_group_routes_test.cpp
        core/device_group_routes.cpp core/native_instance_state.cpp state/instance_state.cpp core/singleton_device_group.cpp core/input_pnext_copy.cpp)
    target_include_directories(device_group_routes_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(device_group_routes_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(device_group_routes_test)
    add_library(singleton_group_test_driver SHARED EXCLUDE_FROM_ALL tests/singleton_group_test_driver.cpp)
    target_link_libraries(singleton_group_test_driver PRIVATE Vulkan::Headers dl)
    target_link_options(singleton_group_test_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_executable(singleton_group_gpu_test EXCLUDE_FROM_ALL tests/singleton_group_gpu_test.cpp)
    target_include_directories(singleton_group_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(singleton_group_gpu_test PRIVATE Vulkan::Headers dl)
    add_executable(constant_input_test EXCLUDE_FROM_ALL tests/constant_input_test.cpp
        shader/constant_input_lowering.cpp shader/shader_rewriter.cpp shader/storage_buffer_lowering.cpp)
    foreach(rewriter_test subgroup_broadcast_test subgroup_basic_test storage_buffer_lowering_test constant_input_test)
        target_sources(${rewriter_test} PRIVATE shader/relaxed_block_layout.cpp)
    endforeach()
    target_include_directories(constant_input_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(constant_input_test PRIVATE Vulkan::Headers
        ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB})
    vkfix_sanitize_test(constant_input_test)
    add_library(storage_buffer_test_driver SHARED EXCLUDE_FROM_ALL tests/storage_buffer_test_driver.cpp)
    target_link_libraries(storage_buffer_test_driver PRIVATE Vulkan::Headers dl)
    target_link_options(storage_buffer_test_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_executable(storage_buffer_gpu_test EXCLUDE_FROM_ALL tests/storage_buffer_gpu_test.cpp)
    target_include_directories(storage_buffer_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(storage_buffer_gpu_test PRIVATE Vulkan::Headers SPIRV-Tools-static dl)
    target_include_directories(dispatch_base_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(dispatch_base_gpu_test PRIVATE Vulkan::Headers SPIRV-Tools-static dl)
    add_library(dispatch_base_test_driver SHARED EXCLUDE_FROM_ALL tests/dispatch_base_test_driver.cpp)
    target_link_libraries(dispatch_base_test_driver PRIVATE Vulkan::Headers dl)
    target_link_options(dispatch_base_test_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_library(multiview_test_driver SHARED EXCLUDE_FROM_ALL tests/multiview_test_driver.cpp core/extension_dependencies.cpp)
    add_executable(msaa_resolve_probe_test EXCLUDE_FROM_ALL tests/msaa_resolve_probe_test.cpp)
    add_executable(msaa_resolve_image_test EXCLUDE_FROM_ALL tests/msaa_resolve_image_test.cpp)
    target_include_directories(msaa_resolve_image_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(msaa_resolve_image_test PRIVATE Vulkan::Headers)
    vkfix_sanitize_test(msaa_resolve_image_test)
    target_include_directories(msaa_resolve_probe_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(msaa_resolve_probe_test PRIVATE Vulkan::Headers dl)
    target_include_directories(multiview_test_driver BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(multiview_test_driver PRIVATE Vulkan::Headers ${VKFIX_BOUNDS_SPIRV_TARGET} dl)
    target_link_options(multiview_test_driver PRIVATE "-Wl,-Bsymbolic-functions")
    add_executable(subgroup_broadcast_gpu_test EXCLUDE_FROM_ALL tests/subgroup_broadcast_gpu_test.cpp)
    target_include_directories(subgroup_broadcast_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(subgroup_broadcast_gpu_test PRIVATE vulkan_fix Vulkan::Headers SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    add_executable(promoted_properties_test EXCLUDE_FROM_ALL
        tests/promoted_properties_test.cpp core/promoted_properties.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(promoted_properties_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(promoted_properties_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(promoted_properties_test)
    add_executable(core_properties_gpu_test EXCLUDE_FROM_ALL tests/core_properties_gpu_test.cpp)
    target_include_directories(core_properties_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(core_properties_gpu_test PRIVATE vulkan_fix ${LOG_LIB} vulkan dl)
    add_executable(promoted_features_test EXCLUDE_FROM_ALL
        tests/promoted_features_test.cpp core/promoted_features.cpp
        core/subgroup_broadcast.cpp core/promoted_properties.cpp core/native_instance_state.cpp state/instance_state.cpp)
    target_include_directories(promoted_features_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(promoted_features_test PRIVATE Vulkan::Headers ${LOG_LIB})
    vkfix_sanitize_test(promoted_features_test)
    add_executable(swapchain_gpu_window_test EXCLUDE_FROM_ALL tests/swapchain_gpu_window_test.cpp)
    target_include_directories(swapchain_gpu_window_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(swapchain_gpu_window_test PRIVATE vulkanfix_runtime vulkan android mediandk ${LOG_LIB})
    add_executable(swapchain_window_test EXCLUDE_FROM_ALL tests/swapchain_window_test.cpp runtime/swapchain_window.cpp runtime/android_surfaces.cpp)
    target_include_directories(swapchain_window_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(swapchain_window_test PRIVATE Vulkan::Headers android mediandk)
    add_executable(imageless_gpu_test EXCLUDE_FROM_ALL tests/imageless_gpu_test.cpp)
    target_include_directories(imageless_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(imageless_gpu_test PRIVATE Vulkan::Headers ${LOG_LIB} dl)
    add_executable(core_features_gpu_test EXCLUDE_FROM_ALL tests/core_features_gpu_test.cpp)
    target_include_directories(core_features_gpu_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(core_features_gpu_test PRIVATE vulkan_fix ${LOG_LIB} vulkan dl)
    # Deterministic regression runner with a mock driver; no GPU is required.
    # Explicit target only, to avoid duplicating the native build during packaging.
    add_executable(compatibility_regression_test EXCLUDE_FROM_ALL
        tests/compatibility_regression_test.cpp
        tests/device_routing_regression_cases.cpp
        tests/command_pool_regression_cases.cpp
        tests/divisor_pipeline_regression_cases.cpp
        tests/vertex_pipeline_cache_regression_cases.cpp
        tests/core11_regression_cases.cpp
        tests/core11_native_routes_regression_cases.cpp
        tests/core11_pipeline_lifetime_cases.cpp
        tests/image_resource_runtime_cases.cpp
        tests/memory_resource_runtime_cases.cpp
        tests/descriptor_resource_runtime_cases.cpp
        tests/shader_resource_runtime_cases.cpp
        tests/command_resource_runtime_cases.cpp
        tests/queue_execution_runtime_cases.cpp
        tests/draw_command_runtime_cases.cpp
        tests/binding_command_runtime_cases.cpp
        tests/image_command_runtime_cases.cpp
        tests/rendering_runtime_cases.cpp
        tests/imageless_runtime_cases.cpp
        tests/device_lifecycle_runtime_cases.cpp
        tests/physical_query_runtime_cases.cpp
        tests/auxiliary_resource_runtime_cases.cpp
        tests/instance_lifecycle_runtime_cases.cpp
        tests/presentation_runtime_cases.cpp
        tests/device_address_runtime_cases.cpp
        tests/resource_query_runtime_cases.cpp
        tests/command_scope_runtime_cases.cpp
        tests/timeline_regression_cases.cpp
        tests/push_descriptor_regression_cases.cpp
        tests/mali_tiler_regression_cases.cpp
    )
    if(VULKAN_FIX_SANITIZE_TESTS)
        # Instrument these translation units with the runner and its sanitizer-specific SPIRV libraries.
        target_sources(compatibility_regression_test PRIVATE
            pipe/command_replay.cpp ${CORE_SOURCES} ${BACKEND_SOURCES} ${STATE_SOURCES} ${POLICY_SOURCES} ${RUNTIME_SOURCES} ${SHADER_SOURCES} ${MODULE_SOURCES})
    else()
        target_sources(compatibility_regression_test PRIVATE
            $<TARGET_OBJECTS:vulkanfix_core> $<TARGET_OBJECTS:vulkanfix_modules>)
        target_link_libraries(compatibility_regression_test PRIVATE vulkanfix_runtime vulkanfix_pipe)
        # Use the Android Clang LTO driver when consuming production bitcode,
        # including its target-specific TLS lowering.
        target_link_options(compatibility_regression_test PRIVATE $<${VKFIX_RELEASE_CONFIG}:-flto=thin>)
    endif()
    target_include_directories(compatibility_regression_test BEFORE PRIVATE
        $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>
    )
    target_link_libraries(compatibility_regression_test PRIVATE
        Vulkan::Headers ${VKFIX_TEST_SPIRV_OPT_TARGET} ${VKFIX_BOUNDS_SPIRV_TARGET} ${LOG_LIB} ${ANDROID_LIB} dl
    )
    vkfix_sanitize_test(compatibility_regression_test)
    add_executable(vertex_store_gpu_test EXCLUDE_FROM_ALL tests/vertex_store_gpu_test.cpp)
    target_include_directories(vertex_store_gpu_test BEFORE PRIVATE $<TARGET_PROPERTY:vulkan_fix,INCLUDE_DIRECTORIES>)
    target_link_libraries(vertex_store_gpu_test PRIVATE
        vulkan_fix vulkanfix_shader SPIRV-Tools-static ${LOG_LIB} vulkan dl)
    target_link_options(vertex_store_gpu_test PRIVATE $<${VKFIX_RELEASE_CONFIG}:-flto=thin>)
endif()
