cmake_minimum_required(VERSION 3.28)
project(gemma4_engine LANGUAGES CXX CUDA)

# ---- target: RTX 5060 Laptop, Blackwell GeForce. "120a" (arch-specific) is required for the
#      block-scaled FP4/FP6/FP8 mma.sync instructions; plain "120" silently lacks them.
set(CMAKE_CUDA_ARCHITECTURES 120a)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Host: i7-14650HX (Raptor Lake): AVX2 + AVX-VNNI, no AVX-512.
set(HOST_ARCH_FLAGS -march=raptorlake -mavxvnni -mfma -mf16c)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
string(APPEND CMAKE_CUDA_FLAGS " --expt-relaxed-constexpr -lineinfo -Xptxas=-v,-warn-spills")

find_package(CUDAToolkit REQUIRED)  # cuBLAS / cuBLASLt are the only external libraries allowed (plus CUTLASS headers)

# ---- reusable libraries (model-agnostic) ----
add_library(engine_core STATIC
  engine/core/mmap_file.cpp
  engine/core/thread_pool.cpp)
target_include_directories(engine_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(engine_core PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(engine_core PUBLIC CUDA::cudart pthread)

add_library(engine_kernels STATIC
  engine/kernels/cpu/q4_cpu.cpp
  engine/kernels/cuda/ops.cu
  engine/kernels/cuda/hostlink.cu
  engine/kernels/cuda/gemm_q4s.cu
  engine/kernels/cuda/gemm_lowp.cu
  engine/kernels/cuda/gemv_fused.cu
  engine/moe/expert_cache.cpp
  engine/moe/adaptive_cache.cpp
  engine/moe/host_store.cpp)
target_compile_options(engine_kernels PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${HOST_ARCH_FLAGS}>)
target_link_libraries(engine_kernels PUBLIC engine_core)

# ---- the one model ----
add_library(gemma4_26b STATIC
  engine/models/gemma4_26b/kernels.cu
  engine/models/gemma4_26b/fused.cu
  engine/models/gemma4_26b/weights.cpp
  engine/models/gemma4_26b/model.cpp
  engine/models/gemma4_26b/drafter.cpp
  engine/models/gemma4_26b/drafter.cu
  engine/models/gemma4_26b/verify.cpp
  engine/models/gemma4_26b/tokenizer.cpp)
target_compile_options(gemma4_26b PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${HOST_ARCH_FLAGS}>)
target_link_libraries(gemma4_26b PUBLIC engine_kernels)

add_library(engine_server STATIC
  engine/server/http.cpp
  engine/server/json.cpp)
target_include_directories(engine_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(g4-server
  engine/models/gemma4_26b/server_main.cpp
  engine/models/gemma4_26b/session.cpp)
target_compile_options(g4-server PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(g4-server PRIVATE gemma4_26b engine_server)

add_executable(g4 engine/models/gemma4_26b/main.cpp)
target_compile_options(g4 PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(g4 PRIVATE gemma4_26b)

# ---- tools ----
add_executable(lmhead_check tools/lmhead_exp/lmhead_check.cu)
target_link_libraries(lmhead_check PRIVATE gemma4_26b)
add_executable(lmhead_exp tools/lmhead_exp/lmhead_exp.cu)
target_link_libraries(lmhead_exp PRIVATE gemma4_26b)
add_executable(lmhead_mixed tools/lmhead_exp/lmhead_mixed.cu)
target_link_libraries(lmhead_mixed PRIVATE gemma4_26b)
add_executable(trace_routing tools/trace_routing/trace_routing.cpp)
target_compile_options(trace_routing PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(trace_routing PRIVATE gemma4_26b)
add_executable(attn_check tools/attn_check/attn_check.cpp)
target_link_libraries(attn_check PRIVATE gemma4_26b)
add_executable(spec_accept tools/spec_accept/spec_accept.cpp)
target_link_libraries(spec_accept PRIVATE gemma4_26b)
add_executable(spec_decode tools/spec_decode/spec_decode.cpp)
target_link_libraries(spec_decode PRIVATE gemma4_26b)
add_executable(profile_decode tools/profile_decode/profile_decode.cpp)
target_compile_options(profile_decode PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(profile_decode PRIVATE gemma4_26b)
add_executable(probe tools/probe/probe.cu)
target_link_libraries(probe PRIVATE CUDA::cudart CUDA::cuda_driver)
add_executable(test_gemm tests/test_gemm.cu)
target_link_libraries(test_gemm PRIVATE engine_kernels)
add_executable(test_attention tests/test_attention.cu)
target_link_libraries(test_attention PRIVATE gemma4_26b)
add_executable(tune_multi tools/bench_kernels/tune_multi.cu)
target_link_libraries(tune_multi PRIVATE engine_kernels)
add_executable(bench_kernels tools/bench_kernels/bench_kernels.cu)
target_link_libraries(bench_kernels PRIVATE gemma4_26b)
add_executable(bench_kv tools/bench_kv/bench_kv.cu)
target_link_libraries(bench_kv PRIVATE gemma4_26b)
add_executable(mma_peak tools/probe/mma_peak.cu)
target_link_libraries(mma_peak PRIVATE gemma4_26b)
add_executable(emu_formats tools/bench_gemm/emu_formats.cpp)
target_compile_options(emu_formats PRIVATE -O3)
add_executable(bench_lowp tools/bench_gemm/bench_lowp.cu)
target_link_libraries(bench_lowp PRIVATE engine_kernels)
add_executable(bench_gemm tools/bench_gemm/bench_gemm.cu)
target_link_libraries(bench_gemm PRIVATE gemma4_26b)
add_executable(bench_moe_batched tools/bench_moe/bench_moe_batched.cpp)
target_compile_options(bench_moe_batched PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(bench_moe_batched PRIVATE engine_kernels)
add_executable(bench_moe tools/bench_moe/bench_moe.cpp)
target_compile_options(bench_moe PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(bench_moe PRIVATE engine_kernels)
add_executable(tune_gemv tools/bench_kernels/tune_gemv.cu)
target_link_libraries(tune_gemv PRIVATE engine_kernels)
add_executable(tune_moe tools/bench_kernels/tune_moe.cu)
target_link_libraries(tune_moe PRIVATE gemma4_26b)
add_executable(bench_cpu_expert tools/bench_moe/bench_cpu_expert.cpp)
target_compile_options(bench_cpu_expert PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(bench_cpu_expert PRIVATE engine_kernels)
add_executable(copy_cpu_cost tools/probe/copy_cpu_cost.cu)
target_link_libraries(copy_cpu_cost PRIVATE CUDA::cudart)
add_executable(pinned_read tools/probe/pinned_read.cu)
target_compile_options(pinned_read PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mavx2>)
target_link_libraries(pinned_read PRIVATE CUDA::cudart pthread)
add_executable(zero_copy tools/probe/zero_copy.cu)
target_compile_options(zero_copy PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mavx2>)
target_link_libraries(zero_copy PRIVATE CUDA::cudart pthread)
add_executable(pin_probe tools/probe/pin_probe.cu)
target_link_libraries(pin_probe PRIVATE CUDA::cudart)
add_executable(cpubw tools/cpubw/cpubw.cpp)
target_compile_options(cpubw PRIVATE ${HOST_ARCH_FLAGS})
target_link_libraries(cpubw PRIVATE pthread)
