include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS "-fsycl")
check_cxx_source_compiles("#include <sycl/sycl.hpp>
int main() { sycl::queue q; q.single_task([] {}).wait_and_throw(); }" TINTERO_HAS_SYCL)
cmake_pop_check_state()
if(NOT TINTERO_HAS_SYCL)
  message(FATAL_ERROR "SYCL requires a compiler and runtime with -fsycl. Configure a fresh build with -DCMAKE_CXX_COMPILER=icpx.")
endif()

add_library(tintero_sycl STATIC src/sycl/projection.cpp)
target_include_directories(tintero_sycl PUBLIC src)
target_compile_definitions(tintero_sycl PUBLIC TINTERO_SYCL=1)
target_compile_options(tintero_sycl PUBLIC -fsycl)
target_link_options(tintero_sycl PUBLIC -fsycl)
add_executable(tintero-sycl-check src/sycl/check.cpp)
target_link_libraries(tintero-sycl-check PRIVATE tintero_sycl)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(nemo-mtp-b50 EXCLUDE_FROM_ALL src/nemochonk/mtp_b50.cpp)
  target_compile_options(nemo-mtp-b50 PRIVATE -fsycl)
  target_link_options(nemo-mtp-b50 PRIVATE -fsycl)
endif()

add_executable(tintero-qwen4-sycl
  src/sycl/main.cpp src/sycl/weights.cpp src/sycl/score_engine.cpp
  src/systemone/score_session.cpp
  src/qwen4/attention.cpp src/qwen4/recurrent.cpp src/qwen4/moe.cpp
  src/qwen4/ple.cpp src/qwen4/model.cpp)
target_link_libraries(tintero-qwen4-sycl PRIVATE tintero_sycl Threads::Threads)

add_executable(tintero-lfm3-sycl
  src/sycl/lfm3_main.cpp src/sycl/lfm3.cpp
  src/systemone/setscore_session.cpp src/systemone/score_session.cpp)
target_link_libraries(tintero-lfm3-sycl PRIVATE tintero_sycl Threads::Threads)

# The host can rank independent causal queries concurrently during prefill.
find_package(TBB 2021 QUIET CONFIG COMPONENTS tbb)
if(TARGET TBB::tbb)
  target_link_libraries(tintero-qwen4-sycl PRIVATE TBB::tbb)
  target_compile_definitions(tintero-qwen4-sycl PRIVATE TINTERO_SYCL_TBB=1)
endif()

if(TINTERO_BUILD_TESTS)
  enable_testing()
  option(TINTERO_SYCL_TEST_CPU "Explicitly run SYCL tests on a CPU instead of Intel GPU" OFF)
  option(TINTERO_SYCL_TEST_XMX "Run grouped attention tests on an XMX-capable Intel GPU" OFF)
  if(TINTERO_SYCL_TEST_CPU AND TINTERO_SYCL_TEST_XMX)
    message(FATAL_ERROR "XMX tests require an Intel GPU. Disable TINTERO_SYCL_TEST_CPU.")
  endif()
  if(TINTERO_SYCL_TEST_CPU)
    set(sycl_test_args --cpu)
  endif()
  add_test(NAME sycl_projection COMMAND tintero-sycl-check ${sycl_test_args})
  add_executable(systemone_score_session_test tests/systemone_score_session_test.cpp src/systemone/score_session.cpp)
  add_test(NAME systemone_score_session_test COMMAND systemone_score_session_test)
  add_test(NAME systemone_score_session_profile_test
           COMMAND ${CMAKE_COMMAND}
                   -DTEST_BINARY=$<TARGET_FILE:systemone_score_session_test>
                   -P ${PROJECT_SOURCE_DIR}/tests/systemone_score_session_profile_test.cmake)
  add_executable(systemone_setscore_session_test tests/systemone_setscore_session_test.cpp src/systemone/setscore_session.cpp src/systemone/score_session.cpp)
  add_test(NAME systemone_setscore_session_test COMMAND systemone_setscore_session_test)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME sycl_gguf COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_gguf_test.py
           $<TARGET_FILE:tintero-sycl-check> ${sycl_test_args})
  add_test(NAME sycl_qwen4 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_qwen4_smoke.py
           $<TARGET_FILE:tintero-qwen4-sycl> ${sycl_test_args})
  set_tests_properties(sycl_qwen4 PROPERTIES TIMEOUT 300)
  if(NOT TINTERO_SYCL_TEST_CPU)
    add_test(NAME sycl_qwen35 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/qwen35_sycl_parity.py
             $<TARGET_FILE:tintero-qwen4-sycl> --weight-types F32 --prompt-lengths 6 --gen 2 --cache-mib 512)
    set_tests_properties(sycl_qwen35 PROPERTIES TIMEOUT 600)
  endif()
  add_test(NAME sycl_score COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_score_smoke.py
           $<TARGET_FILE:tintero-qwen4-sycl> ${sycl_test_args})
  set_tests_properties(sycl_score PROPERTIES TIMEOUT 600)
  if(NOT TINTERO_SYCL_TEST_CPU)
    add_test(NAME sycl_lfm3 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_lfm3_smoke.py
             $<TARGET_FILE:tintero-lfm3-sycl>)
    set_tests_properties(sycl_lfm3 PROPERTIES TIMEOUT 600)
  endif()
  if(TINTERO_SYCL_TEST_XMX)
    add_test(NAME sycl_qwen4_xmx COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_qwen4_smoke.py
             $<TARGET_FILE:tintero-qwen4-sycl> --xmx)
    set_tests_properties(sycl_qwen4_xmx PROPERTIES TIMEOUT 300)
  endif()
  if(TINTERO_SYCL_TEST_CPU)
    find_program(TINTERO_OCLOC ocloc)
    if(TINTERO_OCLOC)
      add_test(NAME sycl_b50_offline COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/sycl_b50_offline.py
               $<TARGET_FILE:tintero-sycl-check> ${TINTERO_OCLOC})
    endif()
  endif()
endif()
