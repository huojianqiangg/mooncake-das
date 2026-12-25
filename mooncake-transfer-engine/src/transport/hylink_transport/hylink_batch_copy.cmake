if(NOT TARGET hylink_batch_copy)
  find_program(HYLINK_HIPCC hipcc HINTS "${HIP_ROOT_DIR}/bin" "$ENV{DTK_HOME}/bin" REQUIRED)
  set(kernel "${CMAKE_CURRENT_LIST_DIR}/hylink_batch_copy.hip")
  set(headers "${CMAKE_CURRENT_LIST_DIR}/../../../include")
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/hylink_batch_copy.o")
  add_custom_command(
    OUTPUT "${obj}"
    COMMAND "${HYLINK_HIPCC}" -std=c++17 -O3 -fPIC -DUSE_HIP "-I${headers}"
            -x hip -c "${kernel}" -o "${obj}"
    DEPENDS "${kernel}" "${headers}/transport/hylink_transport/hylink_batch_copy.h"
            "${headers}/hip_device_guard.h"
    VERBATIM)
  add_library(hylink_batch_copy STATIC "${obj}")
  set_target_properties(hylink_batch_copy PROPERTIES LINKER_LANGUAGE CXX)
endif()
