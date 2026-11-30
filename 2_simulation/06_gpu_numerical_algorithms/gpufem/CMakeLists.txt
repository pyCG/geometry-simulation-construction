# gpufem C++ core (milestone M2): builds the pybind11 extension gpufem._core into src/gpufem/.
#
#   cmake -S . -B build -DPython_EXECUTABLE=../../Parametrization/bin/python
#   cmake --build build -j
#
# OpenMP: on macOS, Apple clang has no OpenMP runtime; Homebrew's libomp is used if present
# (brew install libomp). Without it the extension builds serial. -DGPUFEM_OPENMP=OFF forces serial.
cmake_minimum_required(VERSION 3.18)
project(gpufem_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core src/cpp/gpufem_core.cpp)
target_compile_options(_core PRIVATE -O3 -Wall)

option(GPUFEM_OPENMP "Build with OpenMP if it is found" ON)
if(GPUFEM_OPENMP)
  if(APPLE AND NOT OpenMP_ROOT)
    foreach(prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS "${prefix}/include/omp.h")
        set(OpenMP_ROOT "${prefix}")
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "gpufem: OpenMP ON (${OpenMP_CXX_LIBRARIES})")
  else()
    message(STATUS "gpufem: OpenMP not found, building serial")
  endif()
endif()

# CUDA (milestone M3; the Python GPU path gpufem.gpu needs only CuPy, this builds the standalone CUDA program): one build for the H100 of CLAIX (sm_90) and the B200 of
# Engaging (sm_100), plus PTX for later GPUs. sm_100 needs CUDA >= 12.8. Kernels use no Blackwell-only features,
# so the same source runs on both. See cluster/README.md.
option(GPUFEM_CUDA "Enable the CUDA language for the M3 kernels" OFF)
if(GPUFEM_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "90-real;100-real;90-virtual")
  endif()
  enable_language(CUDA)
  message(STATUS "gpufem: CUDA ON, architectures ${CMAKE_CUDA_ARCHITECTURES}")
  # M3: the CUDA C++ Jacobi-PCG (same program as `make` in results/M3/cuda), built only where that folder is present
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/results/M3/cuda/pcg.cu")
    add_executable(pcg_cuda results/M3/cuda/pcg.cu)
    set_target_properties(pcg_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/results/M3/cuda")
    target_compile_options(pcg_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  else()
    message(STATUS "gpufem: results/M3/cuda/pcg.cu not in this tree, the standalone pcg_cuda target is skipped")
  endif()
endif()

set_target_properties(_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/gpufem"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpufem")
