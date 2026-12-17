cmake_minimum_required(VERSION 3.24)
project(tintero LANGUAGES CXX)

function(tintero_option name description default)
  foreach(alias IN LISTS ARGN)
    if(DEFINED ${alias})
      message(STATUS "${alias} is deprecated. Use ${name}.")
      if(NOT DEFINED ${name})
        # Leave legacy values in their own cache entries so they can be changed on reconfigure.
        set(${name} "${${alias}}")
      endif()
    endif()
  endforeach()
  option(${name} "${description}" "${default}")
  set(${name} "${${name}}" PARENT_SCOPE)
endfunction()

tintero_option(TINTERO_ENABLE_HIP "Build for AMD RDNA 2, 3, 3.5 and 4" OFF
  MAYA_ENABLE_HIP STRATA_ENABLE_HIP)
tintero_option(TINTERO_ENABLE_CUDA "Build for NVIDIA Turing or newer" OFF
  MAYA_ENABLE_CUDA STRATA_ENABLE_CUDA)
tintero_option(TINTERO_ENABLE_METAL "Build for Apple Silicon with Metal" OFF
  MAYA_ENABLE_METAL STRATA_ENABLE_METAL)
option(TINTERO_ENABLE_SYCL "Build experimental Intel GPU projection kernels" OFF)
tintero_option(TINTERO_BUILD_TESTS "Build numerical reference tests" ON
  MAYA_BUILD_TESTS STRATA_BUILD_TESTS BUILD_TESTING)
# Use native wave32 WMMA for Qwen4 FP16 prompt tiles on gfx1100.
# Other targets and -DTINTERO_QWEN4_RDNA3_WMMA=OFF keep the portable paths.
tintero_option(TINTERO_QWEN4_RDNA3_WMMA "Qwen4 prompt tiles on the RDNA 3 matrix core" ON
  QWEN4_MMA_RDNA3_WMMA)

# The test block below still uses these names.
set(STRATA_BUILD_TESTS "${TINTERO_BUILD_TESTS}")
set(STRATA_ENABLE_HIP "${TINTERO_ENABLE_HIP}")
set(STRATA_ENABLE_CUDA "${TINTERO_ENABLE_CUDA}")

if((TINTERO_ENABLE_SYCL AND (TINTERO_ENABLE_HIP OR TINTERO_ENABLE_CUDA OR TINTERO_ENABLE_METAL)) OR
   (TINTERO_ENABLE_HIP AND TINTERO_ENABLE_CUDA) OR
   (TINTERO_ENABLE_METAL AND (TINTERO_ENABLE_HIP OR TINTERO_ENABLE_CUDA)))
  message(FATAL_ERROR "Select one GPU backend per build directory")
elseif(NOT TINTERO_ENABLE_SYCL AND NOT TINTERO_ENABLE_HIP AND NOT TINTERO_ENABLE_CUDA AND NOT TINTERO_ENABLE_METAL)
  return()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
endif()
find_package(Threads REQUIRED)

if(TINTERO_ENABLE_SYCL)
  include(cmake/sycl.cmake)
  return()
endif()

if(TINTERO_ENABLE_METAL)
  include(cmake/metal.cmake)
  return()
endif()

set(ik2_kernel_sources
  src/ik2/ik2_kernels.cu
  src/ik2/ik2_attention_kernels.cu
  src/ik2/ik2_draft_kernels.cu
  src/ik2/ik2_matmul_kernels.cu
  src/ik2/ik2_sampling_kernels.cu
)

set(ik2_engine_sources
  src/ik2/ik2_main.cu
  src/ik2/ik2_prefill.cu
  src/ik2/ik2_decode.cu
)

set(qwen4_gpu_sources
  src/qwen4/weights.cu
  src/qwen4/gpu_engine.cu
  src/qwen4/hadamard.cu
)
set(qwen4_sources
  ${qwen4_gpu_sources}
  src/qwen4/attention.cpp
  src/qwen4/recurrent.cpp
  src/qwen4/ple.cpp
  src/qwen4/moe.cpp
  src/qwen4/model.cpp
  src/qwen4/protocol.cpp
)

if(TINTERO_ENABLE_HIP)
  set(CMAKE_HIP_ARCHITECTURES "gfx1100;gfx1151" CACHE STRING "HIP targets")
  foreach(arch IN LISTS CMAKE_HIP_ARCHITECTURES)
    if(NOT arch MATCHES "^gfx(103[0-6]|110[0-3]|115[01]|120[01])$")
      message(FATAL_ERROR "Unsupported HIP target '${arch}'. Select an RDNA 2, 3, 3.5 or 4 Wave32 target.")
    endif()
  endforeach()
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  find_package(hip CONFIG REQUIRED)
  find_package(hipblas CONFIG REQUIRED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set_source_files_properties(${ik2_kernel_sources} ${ik2_engine_sources}
    src/ik2/ik2_draft.cu tests/ik2_kernels_test.cu tests/ik2_dflash2_test.cu ${qwen4_gpu_sources}
    tests/qwen4_mma_emulation_test.cu tests/qwen4_top20_test.cu tests/qwen4_head_proxy_test.cu
    tests/qwen4_elastic_vmm_test.cu tests/qwen4_iq_lowbit_test.cu tests/qwen4_qsa_topk_test.cu
    tests/qwen4_mma_wmma_parity_test.cu tests/qwen4_dense_wmma_parity_test.cu
    tests/qwen4_router_fp32_test.cu tests/qwen4_prefill_fp16_test.cu tests/qwen4_mixer_test.cu
    tests/qwen4_ple_prefill_test.cu tests/qwen4_recurrent_test.cu tests/qwen4_moe_down_test.cu tests/qwen4_splitkv_test.cu
    tests/qwen4_hadamard_gpu_test.cu tests/qwen4_tq1_0_test.cu
    PROPERTIES LANGUAGE HIP)
else()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(DEFINED ENV{CUDAARCHS})
      set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
    else()
      set(CMAKE_CUDA_ARCHITECTURES 80-real CACHE STRING "CUDA architectures")
    endif()
  endif()
  # Older CMake releases accept numeric architectures during compiler discovery.
  # Restore the requested architecture-specific feature set on the actual build targets below.
  set(requested_archs "${CMAKE_CUDA_ARCHITECTURES}")
  string(REGEX REPLACE "(90|120|121)a" "\\1" CMAKE_CUDA_ARCHITECTURES "${requested_archs}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_ARCHITECTURES "${requested_archs}")
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  set(archs "")
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(NOT arch MATCHES "^([0-9]+)(a?)(-(real|virtual))?$" OR
       (NOT CMAKE_MATCH_1 EQUAL 75 AND CMAKE_MATCH_1 LESS 80))
      message(FATAL_ERROR "Select explicit CUDA architectures 75 or >= 80, got '${arch}'")
    endif()
    string(REGEX REPLACE "^(90|120|121)($|-)" "\\1a\\2" arch "${arch}")
    list(APPEND archs "${arch}")
  endforeach()
  if(NOT archs)
    message(FATAL_ERROR "No native CUDA device detected. Set CMAKE_CUDA_ARCHITECTURES explicitly.")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${archs}")
endif()

add_library(ik2_kernels STATIC ${ik2_kernel_sources})
target_include_directories(ik2_kernels PUBLIC src/ik2)
add_library(ik2_draft STATIC src/ik2/ik2_draft.cu)
target_link_libraries(ik2_draft PUBLIC ik2_kernels)
add_executable(tintero ${ik2_engine_sources} src/ik2/ik2_cpu.cpp src/prefix_store.cpp src/persistent_prefix.cpp)
target_link_libraries(tintero PRIVATE ik2_draft Threads::Threads)

if(TINTERO_ENABLE_HIP)
  set(compat "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat")
  target_sources(ik2_kernels PRIVATE src/ik2/ik2_rdna3.hip)
  target_include_directories(ik2_kernels PUBLIC "${compat}")
  target_compile_options(ik2_kernels PUBLIC "SHELL:-include ${compat}/cuda_runtime.h")
  target_compile_options(ik2_kernels PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=on>")
  target_compile_definitions(ik2_kernels PUBLIC STRATA_USE_HIP=1)
  if(TINTERO_QWEN4_RDNA3_WMMA)
    target_compile_definitions(ik2_kernels PUBLIC QWEN4_MMA_RDNA3_WMMA=1)
  endif()
  target_link_libraries(ik2_kernels PUBLIC hip::host)
  target_link_libraries(ik2_draft PUBLIC roc::hipblas)
  # The native Qwen4 engine compiles its CUDA sources through the same shim (TINTERO_QWEN4_CUDA names the
  # engine, not the vendor).
  target_sources(tintero PRIVATE ${qwen4_sources})
  target_compile_definitions(tintero PRIVATE TINTERO_QWEN4_CUDA=1)
else()
  target_sources(tintero PRIVATE ${qwen4_sources})
  target_compile_definitions(tintero PRIVATE TINTERO_QWEN4_CUDA=1)
  target_link_libraries(tintero PRIVATE CUDA::cuda_driver)
  if(MSVC)
    # Allow CLI startup on Windows without the NVIDIA driver installed.
    target_link_libraries(tintero PRIVATE delayimp)
    target_link_options(tintero PRIVATE /DELAYLOAD:nvcuda.dll)
  endif()
  target_link_libraries(ik2_kernels PUBLIC CUDA::cudart)
  target_link_libraries(ik2_draft PUBLIC CUDA::cublas)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|MSVC")
  find_package(OpenMP QUIET COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_sources(tintero PRIVATE src/ik2/ik2_cpu_deep.cpp)
    if(MSVC)
      set_source_files_properties(src/ik2/ik2_cpu_deep.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
      set_source_files_properties(src/ik2/ik2_cpu_deep.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    endif()
    target_compile_definitions(tintero PRIVATE IK2_HOST_AVX2=1)
    target_link_libraries(tintero PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(TINTERO_ENABLE_CUDA)
    add_library(qwen4_cpu_experts STATIC src/qwen4/cpu_features.cpp src/qwen4/cpu_experts.cpp)
    target_compile_definitions(qwen4_cpu_experts PUBLIC TINTERO_QWEN4_CPU_EXPERTS=1)
    target_link_libraries(qwen4_cpu_experts PUBLIC Threads::Threads)
    if(MSVC)
      set_source_files_properties(src/qwen4/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
      set_source_files_properties(src/qwen4/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
    target_link_libraries(tintero PRIVATE qwen4_cpu_experts)
  endif()
endif()

if(STRATA_BUILD_TESTS)
  add_executable(prefix_store_test tests/prefix_store_test.cpp src/prefix_store.cpp)
  target_link_libraries(prefix_store_test PRIVATE Threads::Threads)
  add_test(NAME prefix_store_test COMMAND prefix_store_test)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(persistent_prefix_test tests/persistent_prefix_test.cpp src/persistent_prefix.cpp)
    target_link_libraries(persistent_prefix_test PRIVATE Threads::Threads)
    add_test(NAME persistent_prefix_test COMMAND persistent_prefix_test)
  endif()
  if(TARGET qwen4_cpu_experts)
    add_executable(qwen4_cpu_experts_test tests/qwen4_cpu_experts_test.cpp)
    target_link_libraries(qwen4_cpu_experts_test PRIVATE qwen4_cpu_experts)
    add_test(NAME qwen4_cpu_experts_test COMMAND qwen4_cpu_experts_test)
    set_tests_properties(qwen4_cpu_experts_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  target_compile_definitions(ik2_kernels PRIVATE IK2_TEST_ATTENTION_REFERENCE)
  add_executable(qwen4_prefill_defaults_test tests/qwen4_prefill_defaults_test.cpp)
  add_test(NAME qwen4_prefill_defaults_test COMMAND qwen4_prefill_defaults_test)
  add_executable(qwen4_prefix_windows_test tests/qwen4_prefix_windows_test.cpp)
  add_test(NAME qwen4_prefix_windows_test COMMAND qwen4_prefix_windows_test)
  add_executable(qwen4_cache_decay_test tests/qwen4_cache_decay_test.cpp)
  add_test(NAME qwen4_cache_decay_test COMMAND qwen4_cache_decay_test)
  add_executable(qwen4_draft_test tests/qwen4_draft_test.cpp)
  add_test(NAME qwen4_draft_test COMMAND qwen4_draft_test)
  add_executable(qwen4_vision_test tests/qwen4_vision_test.cpp)
  add_test(NAME qwen4_vision_test COMMAND qwen4_vision_test)
  add_executable(qwen4_ple_file_rows_test tests/qwen4_ple_file_rows_test.cpp)
  target_link_libraries(qwen4_ple_file_rows_test PRIVATE Threads::Threads)
  add_test(NAME qwen4_ple_file_rows_test COMMAND qwen4_ple_file_rows_test)
  add_executable(qwen4_system_prefix_test tests/qwen4_system_prefix_test.cpp)
  add_test(NAME qwen4_system_prefix_test COMMAND qwen4_system_prefix_test)
  add_executable(qwen4_lora_test tests/qwen4_lora_test.cpp)
  add_test(NAME qwen4_lora_test COMMAND qwen4_lora_test)
  add_executable(qwen4_hadamard_test tests/qwen4_hadamard_test.cpp)
  add_test(NAME qwen4_hadamard_test COMMAND qwen4_hadamard_test)
  add_executable(qwen4_draft_vocab_test tests/qwen4_draft_vocab_test.cpp)
  add_test(NAME qwen4_draft_vocab_test COMMAND qwen4_draft_vocab_test
    "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen4-draft/qwen4-code-es-40960.u32"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen4-draft/qwen4-code-es-81920.u32")
  add_executable(ik2_lora_test tests/ik2_lora_test.cpp)
  target_include_directories(ik2_lora_test PRIVATE src/ik2)
  add_test(NAME ik2_lora_test COMMAND ik2_lora_test)
  add_executable(ik2_spec_policy_test tests/ik2_spec_policy_test.cpp)
  target_include_directories(ik2_spec_policy_test PRIVATE src/ik2)
  if(TINTERO_ENABLE_HIP)
    target_compile_definitions(ik2_spec_policy_test PRIVATE STRATA_USE_HIP=1)
  endif()
  add_test(NAME ik2_spec_policy_test COMMAND ik2_spec_policy_test)
  add_executable(ik2_sampler_test tests/ik2_sampler_test.cpp)
  target_include_directories(ik2_sampler_test PRIVATE src/ik2)
  add_test(NAME ik2_sampler_test COMMAND ik2_sampler_test)
  add_executable(spec_metrics_test tests/spec_metrics_test.cpp)
  target_include_directories(spec_metrics_test PRIVATE src)
  add_test(NAME spec_metrics_test COMMAND spec_metrics_test)
  add_executable(head_bitplane_test tests/head_bitplane_test.cpp)
  target_include_directories(head_bitplane_test PRIVATE src)
  add_test(NAME head_bitplane_test COMMAND head_bitplane_test)
  add_executable(ik2_served_policy_test tests/ik2_served_policy_test.cpp)
  target_include_directories(ik2_served_policy_test PRIVATE src/ik2)
  add_test(NAME ik2_served_policy_test COMMAND ik2_served_policy_test)
  add_executable(ik2_host_store_test tests/ik2_host_store_test.cpp)
  target_include_directories(ik2_host_store_test PRIVATE src/ik2)
  target_link_libraries(ik2_host_store_test PRIVATE Threads::Threads)
  add_test(NAME ik2_host_store_test COMMAND ik2_host_store_test)
  add_executable(ik2_memory_plan_test tests/ik2_memory_plan_test.cpp)
  target_include_directories(ik2_memory_plan_test PRIVATE src/ik2)
  target_link_libraries(ik2_memory_plan_test PRIVATE Threads::Threads)
  add_test(NAME ik2_memory_plan_test COMMAND ik2_memory_plan_test)
  add_executable(ik2_coda_transcode_test tests/ik2_coda_transcode_test.cpp)
  target_include_directories(ik2_coda_transcode_test PRIVATE src/ik2)
  add_test(NAME ik2_coda_transcode_test COMMAND ik2_coda_transcode_test)
  add_executable(ik2_loop_q8_test tests/ik2_loop_q8_test.cpp)
  target_include_directories(ik2_loop_q8_test PRIVATE src/ik2)
  add_test(NAME ik2_loop_q8_test COMMAND ik2_loop_q8_test)
  enable_testing()
  add_executable(ik2_host_ref_test tests/ik2_host_ref_test.cpp src/ik2/ik2_cpu.cpp)
  target_link_libraries(ik2_host_ref_test PRIVATE ik2_kernels Threads::Threads)
  add_executable(ik2_dflash2_test tests/ik2_dflash2_test.cu)
  target_link_libraries(ik2_dflash2_test PRIVATE ik2_draft)
  add_test(NAME ik2_dflash2_test COMMAND ik2_dflash2_test)
  set_tests_properties(ik2_dflash2_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(ik2_kernels_test tests/ik2_kernels_test.cu)
  target_link_libraries(ik2_kernels_test PRIVATE ik2_kernels)
  add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)
  if(STRATA_ENABLE_HIP)
    add_test(NAME ik2_indexed_verify COMMAND ik2_kernels_test --indexed-verify)
    add_test(NAME ik2_projection_parity COMMAND ik2_kernels_test --projection-parity)
    add_test(NAME ik2_batch_group_moe COMMAND ik2_kernels_test --batch-group)
  endif()
  if(STRATA_ENABLE_CUDA)
    add_executable(qwen4_doorbell_test tests/qwen4_doorbell_test.cu)
    add_test(NAME qwen4_doorbell_test COMMAND qwen4_doorbell_test)
    set_tests_properties(qwen4_doorbell_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_top20_test tests/qwen4_top20_test.cu)
    add_test(NAME qwen4_top20_test COMMAND qwen4_top20_test)
    set_tests_properties(qwen4_top20_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_head_proxy_test tests/qwen4_head_proxy_test.cu)
    add_test(NAME qwen4_head_proxy_test COMMAND qwen4_head_proxy_test)
    set_tests_properties(qwen4_head_proxy_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_qsa_topk_test tests/qwen4_qsa_topk_test.cu)
    add_test(NAME qwen4_qsa_topk_test COMMAND qwen4_qsa_topk_test)
    set_tests_properties(qwen4_qsa_topk_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_iq_lowbit_test tests/qwen4_iq_lowbit_test.cu)
    add_test(NAME qwen4_iq_lowbit_test COMMAND qwen4_iq_lowbit_test)
    add_executable(qwen4_tq1_0_test tests/qwen4_tq1_0_test.cu)
    add_test(NAME qwen4_tq1_0_test COMMAND qwen4_tq1_0_test)
    set_tests_properties(qwen4_tq1_0_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_elastic_vmm_test tests/qwen4_elastic_vmm_test.cu)
    target_link_libraries(qwen4_elastic_vmm_test PRIVATE CUDA::cuda_driver)
    add_test(NAME qwen4_elastic_vmm_test COMMAND qwen4_elastic_vmm_test)
    set_tests_properties(qwen4_elastic_vmm_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(ik2_patch2_test tests/ik2_patch2_test.cu)
    target_include_directories(ik2_patch2_test PRIVATE src/ik2)
    target_link_libraries(ik2_patch2_test PRIVATE ik2_kernels)
    add_test(NAME ik2_patch2_test COMMAND ik2_patch2_test)
    set_tests_properties(ik2_patch2_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME ik2_batch_group_mma COMMAND ik2_kernels_test --batch-mma)
    add_test(NAME ik2_blackwell_nvfp4 COMMAND ik2_kernels_test --blackwell)
    set_tests_properties(ik2_blackwell_nvfp4 PROPERTIES SKIP_RETURN_CODE 77)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      find_package(Python3 QUIET COMPONENTS Interpreter)
      if(Python3_Interpreter_FOUND)
        add_library(ik2_cuda_startup_mock SHARED tests/ik2_cuda_startup_mock.cpp)
        target_include_directories(ik2_cuda_startup_mock PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(ik2_cuda_startup_mock PRIVATE Threads::Threads)
        add_test(NAME ik2_cuda_startup_recovery COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/ik2_cuda_startup_test.py"
          $<TARGET_FILE:tintero> $<TARGET_FILE:ik2_cuda_startup_mock>)
        set_tests_properties(ik2_cuda_startup_recovery PROPERTIES TIMEOUT 60)
      endif()
    endif()
  endif()
  add_executable(qwen4_mma_emulation_test tests/qwen4_mma_emulation_test.cu)
  target_include_directories(qwen4_mma_emulation_test PRIVATE src/ik2)
  target_link_libraries(qwen4_mma_emulation_test PRIVATE ik2_kernels)
  add_test(NAME qwen4_mma_emulation_test COMMAND qwen4_mma_emulation_test)
  set_tests_properties(qwen4_mma_emulation_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(qwen4_hadamard_gpu_test tests/qwen4_hadamard_gpu_test.cu src/qwen4/hadamard.cu)
  target_link_libraries(qwen4_hadamard_gpu_test PRIVATE ik2_kernels)
  add_test(NAME qwen4_hadamard_gpu_test COMMAND qwen4_hadamard_gpu_test)
  set_tests_properties(qwen4_hadamard_gpu_test PROPERTIES SKIP_RETURN_CODE 77)
  # The same checks against the NumPy reference of the transform.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME qwen4_hadamard_numpy COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_hadamard_test.py"
      $<TARGET_FILE:qwen4_hadamard_test> $<TARGET_FILE:qwen4_hadamard_gpu_test>)
    set_tests_properties(qwen4_hadamard_numpy PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(STRATA_ENABLE_HIP)
    # Shared Qwen4 kernel tests through the HIP shim, plus the RDNA 3 WMMA parity checks and the
    # gfx1201 projections, mixer, PLE, recurrent and MoE kernels.
    foreach(test qwen4_top20_test qwen4_head_proxy_test qwen4_elastic_vmm_test qwen4_iq_lowbit_test
                 qwen4_qsa_topk_test qwen4_mma_wmma_parity_test qwen4_dense_wmma_parity_test
                 qwen4_router_fp32_test qwen4_prefill_fp16_test qwen4_mixer_test qwen4_ple_prefill_test qwen4_recurrent_test
                 qwen4_moe_down_test qwen4_splitkv_test qwen4_tq1_0_test)
      add_executable(${test} tests/${test}.cu)
      target_link_libraries(${test} PRIVATE ik2_kernels)
      add_test(NAME ${test} COMMAND ${test})
      set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  set_tests_properties(ik2_kernels_test PROPERTIES TIMEOUT 300)
endif()
