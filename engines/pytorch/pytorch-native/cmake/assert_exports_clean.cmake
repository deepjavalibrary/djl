# Post-link export-hygiene guard for libdjl_torch.
# Fails the build if any non-JNI dynamic symbol leaks out of the shared library.
# Invoked via:
#   cmake -DLIB=<path-to-lib> -DIS_APPLE=<0|1> [-DNM_EXECUTABLE=<nm>] -P cmake/assert_exports_clean.cmake

if(NOT DEFINED LIB OR NOT EXISTS "${LIB}")
    message(FATAL_ERROR "assert_exports_clean.cmake: LIB='${LIB}' does not exist")
endif()

if(NOT DEFINED NM_EXECUTABLE OR NM_EXECUTABLE STREQUAL "" OR NOT EXISTS "${NM_EXECUTABLE}")
    find_program(NM_EXECUTABLE nm REQUIRED)
endif()

if(IS_APPLE)
    execute_process(
        COMMAND "${NM_EXECUTABLE}" -gU "${LIB}"
        RESULT_VARIABLE _nm_rc
        OUTPUT_VARIABLE _nm_out
        ERROR_VARIABLE _nm_err
    )
else()
    execute_process(
        COMMAND "${NM_EXECUTABLE}" -D --defined-only "${LIB}"
        RESULT_VARIABLE _nm_rc
        OUTPUT_VARIABLE _nm_out
        ERROR_VARIABLE _nm_err
    )
endif()

if(NOT _nm_rc EQUAL 0)
    message(FATAL_ERROR "nm failed (exit ${_nm_rc}): ${_nm_err}")
endif()

string(REPLACE "\n" ";" _lines "${_nm_out}")
set(_allowed_count 0)
set(_leaked "")

foreach(_line IN LISTS _lines)
    string(STRIP "${_line}" _trimmed)
    if(_trimmed STREQUAL "")
        continue()
    endif()
    # nm output format: "<addr> <type> <name>" (strip optional ELF @version suffix)
    string(REGEX REPLACE "^[^ ]+[ ]+[^ ]+[ ]+([^ @]+).*$" "\\1" _sym "${_trimmed}")
    if(IS_APPLE)
        string(REGEX REPLACE "^_" "" _sym "${_sym}")
    endif()
    if(_sym MATCHES "^(JNI_OnLoad|JNI_OnUnload|Java_ai_djl_pytorch_jni_PyTorchLibrary_[A-Za-z0-9_]+)$")
        math(EXPR _allowed_count "${_allowed_count} + 1")
    else()
        list(APPEND _leaked "${_sym}")
    endif()
endforeach()

if(_allowed_count EQUAL 0)
    message(FATAL_ERROR "assert_exports_clean: found 0 JNI exports in ${LIB}; export map may be broken")
endif()

if(_leaked)
    list(LENGTH _leaked _leak_count)
    string(REPLACE ";" "\n  " _leaked_text "${_leaked}")
    message(FATAL_ERROR
        "assert_exports_clean: ${_leak_count} non-JNI dynamic symbol(s) leaked in ${LIB}:\n  ${_leaked_text}")
endif()

message(STATUS "Export hygiene OK: ${LIB} exports ${_allowed_count} JNI symbol(s), 0 leaked.")
