using Pkg
# Environment for the GPU runs, in test/gpu/env: this checkout of JNavierStokes, CUDA.jl, the system MPI.
#   module load julia openmpi/cuda-12.6/gcc/4.1.6     # a CUDA-aware MPI, then:
#   julia test/gpu/setup.jl
Pkg.activate(joinpath(@__DIR__, "env"))
Pkg.develop(path = joinpath(@__DIR__, "..", ".."))
Pkg.add(["CUDA", "MPI", "MPIPreferences"])
using MPIPreferences
MPIPreferences.use_system_binary()     # openmpi/cuda-12.6/gcc/4.1.6 (CUDA-aware), loaded by the caller
using CUDA
CUDA.set_runtime_version!(v"12.6")     # matches the MPI build; the artifact is fetched here, on the login node
Pkg.instantiate()
Pkg.precompile()
open(io -> println(io, "[JNavierStokes]\nloops = \"kernelabstractions\""), joinpath(@__DIR__, "env", "LocalPreferences.toml"), "a")
println("SETUP DONE")
