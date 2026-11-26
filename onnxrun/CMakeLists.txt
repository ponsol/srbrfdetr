cmake_minimum_required(VERSION 3.20)
project(rfdetr_onnx_infer CXX)

set(CMAKE_CXX_STANDARD 17)

set(ONNXRUNTIME_DIR $ENV{HOME}/onnxruntime)

find_package(OpenCV REQUIRED)

add_executable(rfdetr_onnx_infer rfdetr_onnx_infer.cpp)

target_include_directories(rfdetr_onnx_infer PRIVATE /usr/include/onnxruntime)
target_link_libraries(rfdetr_onnx_infer ${OpenCV_LIBS} onnxruntime)
