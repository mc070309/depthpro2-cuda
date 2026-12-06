cmake_minimum_required(VERSION 3.24)
project(depthpro2_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120a)

find_package(CUDAToolkit REQUIRED)

add_library(depthpro2_core STATIC
    third_party/blackwell/src/arena.cu
    third_party/blackwell/src/safetensors.cpp
    third_party/blackwell/src/mxfp8.cu
    third_party/blackwell/src/nvfp4.cu
    third_party/blackwell/src/gemm.cu
    third_party/blackwell/src/activation.cu
    src/ops/vit_ops.cu
    src/ops/attention.cu
    src/ops/dpt_conv.cu
    src/model_loader.cu
    src/engine.cu
)

target_include_directories(depthpro2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/blackwell/include
)

target_link_libraries(depthpro2_core PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

target_compile_options(depthpro2_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3 --use_fast_math -Xcompiler=/wd4819>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /EHsc /utf-8 /wd4819>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

add_library(depthpro2_cuda SHARED
    src/c_api.cpp
)
target_compile_definitions(depthpro2_cuda PRIVATE DEPTHPRO2_BUILD_DLL)
target_link_libraries(depthpro2_cuda PRIVATE depthpro2_core)
target_compile_options(depthpro2_cuda PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /EHsc /utf-8 /wd4819>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)
