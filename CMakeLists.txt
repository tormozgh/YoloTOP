cmake_minimum_required(VERSION 3.20)
project(YoloTOP VERSION 1.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Link the C++ runtime statically, so the plugin does not depend on the Visual C++
# Redistributable version installed on the user's machine.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(YOLOTOP_AUTHOR "TORMOZGH" CACHE STRING "Author name shown by TouchDesigner")
# The type is saved in .toe files: never change it in a release. Only tests override it.
set(YOLOTOP_OPTYPE "Yolotop" CACHE STRING "Custom operator type")
set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdParty/onnxruntime_dml_1.17.1")
set(DML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdParty/directml")

add_library(detector OBJECT src/YoloDetector.cpp src/OrtRuntime.cpp src/OnnxConvert.cpp)
target_include_directories(detector PUBLIC src "${ORT_DIR}/include")
target_compile_definitions(detector PUBLIC
    WIN32_LEAN_AND_MEAN NOMINMAX ORT_API_MANUAL_INIT _CRT_SECURE_NO_WARNINGS)
target_compile_options(detector PUBLIC /utf-8)

add_library(YoloTOP SHARED src/YoloTOP.cpp)
target_link_libraries(YoloTOP PRIVATE detector)
target_include_directories(YoloTOP PRIVATE TD_SDK/2025)
target_compile_definitions(YoloTOP PRIVATE
    YOLOTOP_OPTYPE="${YOLOTOP_OPTYPE}"
    YOLOTOP_AUTHOR="${YOLOTOP_AUTHOR}"
    YOLOTOP_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    YOLOTOP_VERSION_MINOR=${PROJECT_VERSION_MINOR})

# Console test of the detector. It looks for YoloTOP_runtime next to itself, like the plugin.
add_executable(detector_test tests/detector_test.cpp)
target_link_libraries(detector_test PRIVATE detector)

add_executable(compare_models tests/compare_models.cpp)
target_link_libraries(compare_models PRIVATE detector)
