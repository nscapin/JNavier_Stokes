module JNavierStokes

using MPI, ImplicitGlobalGrid, ParallelStencil, PencilArrays, FFTW, Printf
import PencilArrays: transpose!

@init_parallel_stencil(Threads, Float64, 3, inbounds = true)

include("input.jl")
include("bc.jl")
include("utils.jl")
include("io.jl")
include("grid.jl")
include("poisson.jl")
include("kernels.jl")
include("initial.jl")
include("forcing.jl")
include("components.jl")
include("scalars.jl")
include("output.jl")
include("sanity.jl")
include("sim.jl")

export Sim, run!, run_case, step!, start!, Component, BC, boundary!, Output, Profile, Slice, Field3d, Scalars, param

end
