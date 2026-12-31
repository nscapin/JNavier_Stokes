# GPU scaling run: tgv3d, fully periodic, 30 timed steps after one warm-up step, no output.
#   srun -n <tasks> julia --project=test/gpu/env test/gpu/gpu_scaling.jl <nx> <ny> <nz> <label>
# Prints one line: label, tasks, grid, wall time per step, and the share of it spent in the FFT
# transforms (staged through the host for now), both averaged over tasks.
using CUDA, JuNS, MPI, Printf
nx, ny, nz = parse.(Int, ARGS[1:3]); label = ARGS[4]
const TFFT = Ref(0.0)
@eval JuNS transform!(ax::Axis, p, dim, fwd) =
    (t0 = time(); host!(a -> transform_host!(ax, a, dim, fwd), p, ax.h); $TFFT[] += time() - t0; nothing)
sim = Sim(n = (nx, ny, nz), L = (2π, 2π, 2π), ν = 1/1600, init = :taylor_green, stop = (steps = 31,),
          mem = CuArray, checkpoint = nothing, verbose = false, timing = false)
start!(sim)
advance!(sim)                                   # warm-up: compilation
let n = 0
    CUDA.synchronize(); TFFT[] = 0.0; t0 = time()
    done = false
    while !done
        done = advance!(sim); n += 1
    end
    CUDA.synchronize(); t = time() - t0
    c = sim.g.comm; np = MPI.Comm_size(c)
    tt, tf = MPI.Allreduce(t, +, c)/np, MPI.Allreduce(TFFT[], +, c)/np
    MPI.Comm_rank(c) == 0 && @printf("%-10s tasks %3d  grid %4d x %4d x %4d  %.4e s/step  fft %4.1f %%  (%d steps)\n",
                                     label, np, nx, ny, nz, tt/n, 100tf/tt, n)
end
finish!(sim)
