cmake_minimum_required(VERSION 3.21.0)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
	message(FATAL_ERROR "Do not build in-source. Please remove CMakeCache.txt and the CMakeFiles/ directory. Then build out-of-source.")
endif()

project(openlane_ego_lane_bench VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(nlohmann_json REQUIRED)

file(GLOB EGOLANE_SOURCES "src/*.cpp")

add_library(egolane STATIC ${EGOLANE_SOURCES})

target_include_directories(egolane PUBLIC
	include
	${OpenCV_INCLUDE_DIRS})

target_link_libraries(egolane PUBLIC
	${OpenCV_LIBS}
	Eigen3::Eigen)

add_executable(openlane_ego_lane apps/openlane_runner.cpp)

target_link_libraries(openlane_ego_lane PRIVATE
	egolane
	nlohmann_json::nlohmann_json)
