# One run of a test case, fields on the GPU or on the host.
#   srun -n <tasks> julia --project=test/gpu/env test/gpu/gpu_case.jl <tgv3d|duct|channel> <gpu|cpu> <outdir>
# The MPI decomposition is chosen by the code; with several GPUs per node each task takes its own GPU.
using CUDA, JNavierStokes           # CUDA first, so that ImplicitGlobalGrid picks it up
case, mode, out = ARGS
cases = Dict(
    "tgv3d"   => (n = (128, 128, 128), L = (2π, 2π, 2π), ν = 1/1600, init = :taylor_green),
    "duct"    => (n = (64, 128, 128), ν = 1.0, bc = (y = wall(), z = wall()), bulk_velocity = (x = 1.0,)),
    "channel" => (n = (128, 64, 96), stretch = (:walls, 1.5), L = (2, 1, 1), ν = 0.01, bc = (z = wall(),),
                  init = :poiseuille, implicit = :z, bulk_velocity = (x = 1.0,)))
sim = Sim(; cases[case]..., stop = (steps = 100,), mem = mode == "gpu" ? CuArray : Array, datadir = out, verbose = false)
run!(sim)
