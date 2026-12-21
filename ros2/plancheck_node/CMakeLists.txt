cmake_minimum_required(VERSION 3.24)
project(plancheck_node LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME} msg/RankedPlans.msg msg/Choice.msg DEPENDENCIES std_msgs nav_msgs)
ament_export_dependencies(rosidl_default_runtime)
rosidl_get_typesupport_target(typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)

# VoroNav's C++ core, pinned. Only its library: no tests, benchmarks or Python module.
set(VORONAV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(VORONAV_BUILD_BENCH OFF CACHE BOOL "" FORCE)
include(FetchContent)
FetchContent_Declare(voronav
  GIT_REPOSITORY https://github.com/winxonn44/voro-navi-system.git
  GIT_TAG 387d8b59579ca3287aa86b83e41def96ca2d21bc
  SOURCE_SUBDIR core
  EXCLUDE_FROM_ALL SYSTEM)
FetchContent_MakeAvailable(voronav)

# No fused multiply-add: it rounds differently from the NumPy version this has to match.
add_library(checker STATIC src/checker.cpp)
target_include_directories(checker PUBLIC include)
target_link_libraries(checker PUBLIC voronav::core)
target_compile_options(checker PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -ffp-contract=off)

add_executable(checker_node src/node.cpp)  # the messages already took the package's name
target_link_libraries(checker_node checker ${typesupport})
ament_target_dependencies(checker_node rclcpp sensor_msgs nav_msgs std_msgs)
target_compile_options(checker_node PRIVATE -Wall -Wextra -Wpedantic)

add_executable(check_file src/check_file.cpp)
target_link_libraries(check_file checker)

install(TARGETS checker_node check_file DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/replay.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_checker test/test_checker.cpp)
  target_link_libraries(test_checker checker)
endif()

ament_package()
