#pragma once
// GPU <-> CPU handoff inside a CUDA graph, through mapped pinned host memory (reusable).
//
// Flags are monotonically increasing ints: value = seq * 64 + tag, where `seq` is a per-step counter held in
// device memory and `tag` (1..63) identifies the handoff point within the step. Measured round trip on the
// target machine: ~1.6 us (docs/hardware.md), versus 28-54 us for stream wait-value and ~76 us for a blocking copy.
#include <cuda_runtime.h>

namespace engine::cuda {

// Copies n_floats from device memory to mapped host memory, then publishes *flag = seq*64 + tag
// with system-scope release ordering. Single block.
void hostlink_publish(const float* src_dev, int n_floats, float* dst_host, int* flag_host, const int* seq_dev, int tag,
                      cudaStream_t s);

// Spins until *flag_host == seq*64 + tag (written by the CPU), then copies n_floats from mapped host memory into
// device memory. Gives up after ~4 s and sets *err (device) to the tag, so a dead host cannot hang the GPU forever.
void hostlink_wait(const int* flag_host, const int* seq_dev, int tag, const float* src_host, int n_floats,
                   float* dst_dev, int* err_dev, cudaStream_t s);

// dst_dev[i] = src_host[i] for n ints (step inputs such as token id / position / sequence number).
void hostlink_load_ints(const int* src_host, int n, int* dst_dev, cudaStream_t s);
// The same for larger arrays (one thread per int, all reads in flight at once): a kernel instead of cudaMemcpyAsync,
// so the copy does not queue behind bulk transfers on the (single) copy engine. src_host: mapped pinned memory.
void copy_mapped_ints(const int* src_host, int n, int* dst_dev, cudaStream_t s);

// End of one iteration of a persistent step loop (a WHILE conditional node whose body is one step + this kernel):
// one thread waits until the host decides on the next step, *go_host == seq + 1 (continue) or == -(seq + 1) (stop), with
// seq = *seq_dev (this step's number), and sets the loop condition `cond` accordingly. The host writes the next step's
// inputs before it answers. After ~4 s without an answer it stops the loop and sets *err_dev = 64.
// Why a loop: on this system, consecutive graph launches whose graph contains a conditional node are ~165 us apart on
// the GPU (plain graphs ~4 us, WHILE iterations ~6 us; tools/probe/graph_gap.cu).
void hostlink_loop_gate(const int* go_host, const int* seq_dev, int* err_dev, cudaGraphConditionalHandle cond,
                        cudaStream_t s);

// Profiling marker: one thread writes the GPU's %globaltimer (ns) to *dst (device or mapped host memory) once every
// earlier kernel of the stream has finished. Costs one tiny kernel launch (see tools/profile_decode).
void gpu_timestamp(unsigned long long* dst, cudaStream_t s);
// The same into dst[(*seq_dev & 1) * stride]: double-buffered markers for a persistent loop graph, whose next iteration
// may already run while the host reads this one's.
void gpu_timestamp_alt(unsigned long long* dst, const int* seq_dev, int stride, cudaStream_t s);

}  // namespace engine::cuda
