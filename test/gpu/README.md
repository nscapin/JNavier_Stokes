# GPU tests

`emulate/`: the GPU code path on a laptop. `suite.jl` runs every example with the fields as JLArrays,
with scalar indexing forbidden and host arrays refused in kernels, then its `check.jl`. `jlshim.jl`
supplies what CUDA.jl provides on a real GPU (`unsafe_wrap`, `MPI.Buffer` on device arrays) and
stages the halos through the host (ImplicitGlobalGrid has no JLArray extension).

Real GPUs (job scripts for tiger3, submitted from this folder; outputs in `test/runs/gpu/`):
- `setup.jl`: environment in `env/` with CUDA.jl and a CUDA-aware system MPI, needed by the
  PencilArrays transposes on device buffers.
- `gpu_case.jl`, `compare.jl`, `job_1node.slurm`, `job_2node.slurm`: tgv3d, duct and channel on 1, 2,
  4 GPUs of one node and on 2, 4 nodes, compared with a CPU run.
- `gpu_scaling.jl`, `scale_h200.slurm`, `scale_l40s.slurm`: strong (256^3) and weak (256^3 per GPU)
  scaling, with the share of time spent in the FFTs (still staged through the host).
