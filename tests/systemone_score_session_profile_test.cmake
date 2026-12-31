# Validate TINTERO_SCORE_PROFILE=1 does not alter systemone_score_session_test output
# and that the default (unset) run has empty stderr.
if(NOT DEFINED TEST_BINARY)
  message(FATAL_ERROR "TEST_BINARY is required")
endif()

execute_process(
  COMMAND ${CMAKE_COMMAND} -E env --unset=TINTERO_SCORE_PROFILE "${TEST_BINARY}"
  RESULT_VARIABLE rc_unset
  OUTPUT_VARIABLE out_unset
  ERROR_VARIABLE err_unset)
if(NOT rc_unset EQUAL 0)
  message(FATAL_ERROR "unset run failed rc=${rc_unset}")
endif()
if(NOT err_unset STREQUAL "")
  message(FATAL_ERROR "unset run wrote stderr: ${err_unset}")
endif()

execute_process(
  COMMAND ${CMAKE_COMMAND} -E env TINTERO_SCORE_PROFILE=1 "${TEST_BINARY}"
  RESULT_VARIABLE rc_on
  OUTPUT_VARIABLE out_on
  ERROR_VARIABLE err_on)
if(NOT rc_on EQUAL 0)
  message(FATAL_ERROR "TINTERO_SCORE_PROFILE=1 run failed rc=${rc_on}")
endif()
if(NOT out_on STREQUAL out_unset)
  message(FATAL_ERROR "stdout differs between unset and TINTERO_SCORE_PROFILE=1")
endif()
message(STATUS "systemone_score_session_test: stdout identical, unset stderr empty")
