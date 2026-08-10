#cmake_minimum_required(VERSION 3.18)
#project(paligemma)
#
#set(CMAKE_CXX_STANDARD 20)
#set(CMAKE_CXX_STANDARD_REQUIRED ON)
#
## 1. Configurare OpenCV
#set(OpenCV_DIR "D:/facultate/proiecte_bune/proiect_ssc/opencv/build/x64/vc16/lib")
#find_package(OpenCV REQUIRED)
#
## 2. Configurare LibTorch (Cu CUDA 12.6)
##set(Torch_DIR "D:/facultate/An3/libtorch-win-shared-with-deps-2.13.0+cu126/libtorch/share/cmake/Torch")
#set(Torch_DIR "D:/facultate/proiecte_bune/proiect_ssc/libtorch/share/cmake/Torch")
#
#set(CMAKE_CUDA_COMPILER_VERSION "12.4.99")
#
#find_package(Torch REQUIRED)
#
## 3. Configurare TensorRT (TensorRT 10)
#set(TENSORRT_DIR "D:/facultate/practica_lic/TensorRT-10.11.0.33.Windows.win10.cuda-12.9/TensorRT-10.11.0.33")
#include_directories("${TENSORRT_DIR}/include")
#set(TENSORRT_LIBRARY "${TENSORRT_DIR}/lib/nvinfer_10.lib")
#
## 4. Configurare CUDA Toolkit
#set(CUDA_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4")
#include_directories("${CUDA_DIR}/include")
#set(CUDA_LIBRARY "${CUDA_DIR}/lib/x64/cudart.lib")
#
## 5. Configurare nlohmann/json
#include(FetchContent)
#if(POLICY CMP0135)
#    cmake_policy(SET CMP0135 NEW)
#endif()
#FetchContent_Declare(
#        json
#        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
#)
#FetchContent_MakeAvailable(json)
#
##6. ONNX Runtime
#set(ONNXRUNTIME_DIR "D:/facultate/practica_lic/onnxruntime-win-x64-gpu-1.20.1/onnxruntime-win-x64-gpu-1.20.1")
#include_directories(${ONNXRUNTIME_DIR}/include)
#link_directories(${ONNXRUNTIME_DIR}/lib)
#
#add_executable(paligemma main.cpp)
#
#target_link_libraries(
#        paligemma
#        PRIVATE
#        ${OpenCV_LIBS}
#        ${TORCH_LIBRARIES}
#        "${TENSORRT_LIBRARY}"
#        "${CUDA_LIBRARY}"
#        ${ONNXRUNTIME_DIR}/lib/onnxruntime.lib
#        nlohmann_json::nlohmann_json
#
#)
#
#set_property(TARGET paligemma PROPERTY CXX_STANDARD 20)
#add_custom_command(TARGET paligemma POST_BUILD
#        COMMAND ${CMAKE_COMMAND} -E copy_if_different
#        "D:/facultate/proiecte_bune/proiect_ssc/onnxruntime/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:paligemma>"
#)
#
#if(WIN32)
#    #set(OPENCV_DLL "D:/facultate/An3/An3_sem1/SSC/proiect_ssc/opencv/build/x64/vc16/bin/opencv_world4120d.dll")
#    set(OPENCV_DLL "D:/facultate/proiecte_bune/proiect_ssc/opencv/build/x64/vc16/bin/opencv_world4120.dll")
#    add_custom_command(TARGET paligemma POST_BUILD
#            COMMAND ${CMAKE_COMMAND} -E copy_if_different
#            "${OPENCV_DLL}" "$<TARGET_FILE_DIR:paligemma>"
#    )
#    add_custom_command(TARGET paligemma POST_BUILD
#            COMMAND ${CMAKE_COMMAND} -E copy_if_different
#            "${TENSORRT_DIR}/lib/nvinfer_10.dll" "$<TARGET_FILE_DIR:paligemma>"
#    )
#    add_custom_command(TARGET paligemma POST_BUILD
#            COMMAND ${CMAKE_COMMAND} -E copy_if_different
#            "${TENSORRT_DIR}/lib/nvinfer_plugin_10.dll" "$<TARGET_FILE_DIR:paligemma>"
#    )
#
#    file(GLOB TORCH_DLLS "D:/facultate/An3/libtorch-win-shared-with-deps-2.13.0+cu126/libtorch/lib/*.dll")
#    foreach(DLL ${TORCH_DLLS})
#        add_custom_command(TARGET paligemma POST_BUILD
#                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL}" "$<TARGET_FILE_DIR:paligemma>"
#        )
#    endforeach()
#endif()

cmake_minimum_required(VERSION 3.18)
project(paligemma)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Configurare OpenCV
set(OpenCV_DIR "D:/facultate/proiecte_bune/proiect_ssc/opencv/build/x64/vc16/lib")
find_package(OpenCV REQUIRED)

# 2. Configurare LibTorch (Cu CUDA 12.6)
set(Torch_DIR "D:/facultate/proiecte_bune/proiect_ssc/libtorch/share/cmake/Torch")
set(CMAKE_CUDA_COMPILER_VERSION "12.4.99")
find_package(Torch REQUIRED)

# 3. Configurare TensorRT (TensorRT 10)
set(TENSORRT_DIR "D:/facultate/practica_lic/TensorRT-10.11.0.33.Windows.win10.cuda-12.9/TensorRT-10.11.0.33")
include_directories("${TENSORRT_DIR}/include")
set(TENSORRT_LIBRARY "${TENSORRT_DIR}/lib/nvinfer_10.lib")

# 4. Configurare CUDA Toolkit
#set(CUDA_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4")
#include_directories("${CUDA_DIR}/include")
#set(CUDA_LIBRARY "${CUDA_DIR}/lib/x64/cudart.lib")

# 4. Configurare CUDA Toolkit
set(CUDA_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4")
include_directories("${CUDA_DIR}/include")
set(CUDA_LIBRARY "${CUDA_DIR}/lib/x64/cudart.lib")

# 4b. cuDNN
set(CUDNN_DIR "C:/Program Files/NVIDIA/CUDNN/v9.16")
include_directories("${CUDNN_DIR}/include/12.9")


# 5. Configurare nlohmann/json
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
        json
        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(json)

# 6. Configurare ONNX Runtime (GPU)
set(ONNXRUNTIME_DIR "D:/facultate/practica_lic/onnxruntime-win-x64-gpu-1.20.1/onnxruntime-win-x64-gpu-1.20.1")
include_directories(${ONNXRUNTIME_DIR}/include)
link_directories(${ONNXRUNTIME_DIR}/lib)

add_executable(paligemma main.cpp)

target_link_libraries(
        paligemma
        PRIVATE
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
        "${TENSORRT_LIBRARY}"
        "${CUDA_LIBRARY}"
        ${ONNXRUNTIME_DIR}/lib/onnxruntime.lib
        nlohmann_json::nlohmann_json
)

set_property(TARGET paligemma PROPERTY CXX_STANDARD 20)

if(WIN32)
    set(OPENCV_DLL "D:/facultate/proiecte_bune/proiect_ssc/opencv/build/x64/vc16/bin/opencv_world4120.dll")
    add_custom_command(TARGET paligemma POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OPENCV_DLL}" "$<TARGET_FILE_DIR:paligemma>"
    )
    add_custom_command(TARGET paligemma POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TENSORRT_DIR}/lib/nvinfer_10.dll" "$<TARGET_FILE_DIR:paligemma>"
    )
    add_custom_command(TARGET paligemma POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TENSORRT_DIR}/lib/nvinfer_plugin_10.dll" "$<TARGET_FILE_DIR:paligemma>"
    )

    file(GLOB TORCH_DLLS "D:/facultate/proiecte_bune/proiect_ssc/libtorch/lib/*.dll")
    foreach(DLL ${TORCH_DLLS})
        add_custom_command(TARGET paligemma POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL}" "$<TARGET_FILE_DIR:paligemma>"
        )
    endforeach()

    file(GLOB ONNXRUNTIME_DLLS "${ONNXRUNTIME_DIR}/lib/*.dll")
    foreach(DLL ${ONNXRUNTIME_DLLS})
        add_custom_command(TARGET paligemma POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL}" "$<TARGET_FILE_DIR:paligemma>"
        )
    endforeach()

    file(GLOB CUDNN_DLLS "${CUDNN_DIR}/bin/12.9/*.dll")
    foreach(DLL ${CUDNN_DLLS})
        add_custom_command(TARGET paligemma POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL}" "$<TARGET_FILE_DIR:paligemma>"
        )
    endforeach()


endif()