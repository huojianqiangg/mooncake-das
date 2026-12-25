if(USE_HYLINK)
  file(GLOB XPORT_SOURCES "*.cpp")

  add_library(tent_xport_hylink STATIC ${XPORT_SOURCES})
  include(../../../../src/transport/hylink_transport/hylink_batch_copy.cmake)
  target_include_directories(tent_xport_hylink PRIVATE ../../../../include)
  target_link_libraries(tent_xport_hylink PUBLIC hip::host tent_common
                        PRIVATE hylink_batch_copy)
  target_compile_definitions(tent_xport_hylink PUBLIC USE_HYLINK)
endif()
