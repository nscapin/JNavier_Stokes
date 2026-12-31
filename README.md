# JNavierStokes

A Julia solver for the incompressible Navier–Stokes equations: second-order finite differences
on a staggered grid, pressure projection, and a direct FFT-based Poisson solver, the approach of
the popular solver [CaNS](https://github.com/CaNS-World/CaNS) (P. Costa). The code is organised
in the spirit of [Basilisk](http://basilisk.fr) (S. Popinet): optional physics as components,
loops written with iterators, literate sources, and examples that check themselves.

It handles channels, ducts, cavities, boundary layers and periodic boxes, with optional
transported scalars and Boussinesq buoyancy, on CPUs with MPI; a GPU backend is planned. See
[LICENSE](LICENSE).

## Numerics

- Second-order finite differences on a staggered (MAC) grid; uniform in x and y, uniform or
  stretched in z.
- Low-storage three-stage Runge–Kutta, with pressure correction once per stage.
- Viscous terms explicit, implicit in all directions (Crank–Nicolson), or implicit in z only.
- Pressure Poisson (and implicit Helmholtz) equations solved directly: real-to-real or complex
  FFTs in x and y, chosen by the boundary conditions, plus a tridiagonal solve in z.
- Periodic, Dirichlet and Neumann conditions in any combination on every boundary.
- Constant pressure gradient, constant bulk velocity, or wall-shear-based forcing.
- Scalars: explicit or implicit diffusion, source terms, forcing to a target mean, Boussinesq
  buoyancy.
- Pencil (2D) domain decomposition: halos with ImplicitGlobalGrid, transposes with PencilArrays,
  `@foreach` loops as threaded loops or KernelAbstractions kernels (CPU, CUDA, ROCm, ...).

## A case

A case is a Julia program, as in Basilisk: the parameters are keywords, the outputs are events, and
the program runs the simulation. A channel at constant flow rate with a tracer heated from below:

```julia
using JNavierStokes

sim = Sim(n = (64, 32, 48), L = (4, 2, 1), ν = 1/180,
          stretch = (:walls, 1.5),
          bc = (z = wall(),),                          # x and y periodic
          bulk_velocity = (x = 1.0,),
          init = :poiseuille, perturb = true,
          tracers = [Tracer(κ = 1/180, bc = (z = (dirichlet(1.0), dirichlet(0.0)),))],
          gravity = (0, 0, -1), boussinesq = 0.1,
          implicit = :z,
          stop = (t = 100.0,), checkpoint = (period = 10.0,),
          output = Output(profiles_every = 100))

event(sim; every = 10) do sim                          # any function of the Sim
    sim.istep % 1000 == 0 && println("t = ", sim.time)
end

run!(sim)
```

Run it with `mpirun -n 4 julia --project=<repo> channel.jl`. Boundary conditions are given per
direction, one condition for both sides or a pair (lower, upper): `periodic` (the default),
`wall()` (at rest) or `wall(u = (1, 0, 0))` (moving), `slip()`, `outflow()`, or any combination
with `side(u = (cu, cv, cw), p = cp)`, where each condition is `dirichlet(value)` or
`neumann(value)`. All keywords and their defaults are listed in [`src/setup.jl`](docs/src/setup.md);
the initial fields in [`src/initial.jl`](docs/src/initial.md). Every folder in `examples/` is a
complete case.

## How a run is organised

A run is one object, `Sim`, holding the parameters, the grid, the solvers, the fields
(`sim.u.x`, `sim.u.y`, `sim.u.z`, `sim.p`), the clock and a list of *components*. There is no
global state. The core (momentum, projection, boundary conditions) always runs; everything
optional (scalars, outputs, user additions) is a component, a struct with methods for the hooks it
needs, each called at a fixed point:

```
Sim(; kw...)     build grid, solvers and fields                   -> setup!  check  max_diffusivity
start!(sim)      initial condition or checkpoint                  -> initial!  bound!  output!
advance!(sim)    one time step (repeated until the run is over)
                   before the Runge-Kutta stages                  -> step_begin!
                   each of the 3 stages: momentum, projection     -> substep!  buoyancy
                   after the stages                               -> step_end!
                   logs, outputs, events, checkpoints             -> log_step!  output!  io_fields
finish!(sim)     final outputs                                    -> finalize!
```

`run!(sim)` is `start!`, then `advance!` until it returns `true`, then `finish!`. The same three
calls are what the C interface exposes (below).

### Example: a component

For a quick output an event is enough. A component is for something that keeps state or acts
inside the time step. This one writes the sum of $u_x^2/2 + u_y^2/2 + u_z^2/2$ over all faces
every `every` steps; its parameters are those of its constructor.

```julia
using JNavierStokes, MPI
import JNavierStokes: setup!, step_end!, finalize!

Base.@kwdef mutable struct Energy <: Component
    every::Int = 1
    io::Union{IO,Nothing} = nothing
end

setup!(c::Energy, sim) = MPI.Comm_rank(sim.g.comm) == 0 && (c.io = open(joinpath(sim.datadir, "energy.out"), "w"))

function step_end!(c::Energy, sim)
    sim.istep % c.every == 0 || return
    u, e = sim.u, 0.0
    @foreach reduction(+:e) interior(sim.g) begin
        @foreach_dimension e += 0.5*u.x[I]^2
    end
    e = MPI.Allreduce(e, +, sim.g.comm)
    c.io === nothing || println(c.io, sim.time, " ", e)
end

finalize!(c::Energy, sim) = c.io === nothing || close(c.io)

run!(Sim(n = (32, 32, 32), L = (2π, 2π, 2π), ν = 1/1600, init = :taylor_green, stop = (t = 5.0,),
         components = [Energy(every = 10)]))
```

Tracers (`src/scalars.jl`), field outputs (`src/output.jl`) and events are written the same way. Fields
returned by `io_fields` are saved in checkpoints and read back on restart.

### Loops

Loops over the grid are written with iterators in the spirit of Basilisk (`src/stencil.jl`). A
range `r` is a tuple of index ranges `(ri, rj, rk)`; inside the body `i, j, k` and
`I = CartesianIndex(i, j, k)` are defined. The loop along x is vectorised, threads go to the outer
loop.

```julia
@foreach r begin                       # every cell of r
    p[I] = p[I] + phi[I]
end

@foreach_dimension begin               # written for x, repeated for y and z (_x -> _y -> _z, .x -> .y -> .z)
    f_x = u.x[I + e_x] - u.x[I]
end

@foreach_face r begin                  # the three face components in one pass
    u.x[I] = u.x[I] - dt*hc(m, dim_x, I)*dfw(phi, I, e_x)
end

@foreach x|y r begin                   # only the loops along x and y, k from the enclosing code
    p[i, j, k] = 0.0
end

@foreach_dimension x|y begin           # only the x and y copies
    lap += diffusion(phi, m, I, dim_x, false, 1.0)
end

@foreach reduction(+:s) r begin        # serial, fixed order: the result does not depend on threads
    s += a[I]
end
```

`foreach_boundary(f, g)` calls `f(d, side)` for the physical boundaries owned by this task.

### Calling the solver from other languages

`capi/` builds `libjns.so`, a C library with `jns_init`, `jns_step`, `jns_time`, `jns_istep`,
`jns_field` and `jns_finalize` (see `capi/jns.h` and `src/capi.jl`). A program in C, Fortran or
any language that calls C starts MPI, hands over a communicator and advances the run step by step,
reading the fields in place. The setup is a Julia file that ends with a `Sim`, a case without
its `run!` (`capi/tgv2d.jl`). `capi/driver.c` is an example; its results are bitwise identical to
a run from Julia.

```
cd capi && make
JULIA_PROJECT=<repo> mpirun -n 1 ./driver tgv2d.jl
```

C drivers must be compiled with `-fPIC`, as in `capi/Makefile`.

### Literate sources

Source files and examples are literate documents, as in Basilisk: the top-level `# ` comments
are markdown, equations included, and the rest is code. `julia bin/show.jl src/poisson.jl` renders
a file as a page in the browser (`julia bin/show.jl src examples` for an index of all files). The page
is made in a temporary folder. The same pages, as markdown that GitHub displays, are in
[`docs/`](docs/README.md); `bin/make_docs.sh` remakes them after the sources change.

### Automatic differentiation

The operators and iterators do not fix the number type, so they run on the dual numbers of
ForwardDiff. [`examples/autodiff/autodiff.jl`](examples/autodiff/autodiff.jl) differentiates the energy of a
diffusing periodic field with respect to the viscosity and compares with the exact derivative of
the discrete scheme (agreement to round-off). Run with
`julia --project=examples/autodiff examples/autodiff/autodiff.jl`.

## Layout

```
src/            solver: stencil (iterators, operators), grid, poisson, kernels, bc, io, sim;
                components: scalars, forcing, output; capi (C interface)
bin/show.jl     julia bin/show.jl src/poisson.jl: a source file as a page
bin/make_docs.sh  remakes docs/, the sources as markdown pages
capi/           libjns.c, jns.h, driver.c, tgv2d.jl (setup for the driver), Makefile
docs/           the sources as pages (made by bin/make_docs.sh)
examples/<name>/  <name>.jl, the case; a test has also check.jl (and optionally ref.txt);
                  autodiff/ has its own Project.toml (ForwardDiff)
test/           runtests.jl (runner), Checks.jl (helpers for check.jl)
```

Run a case with MPI, from its folder:

```
mpirun -n 4 julia --project=<repo> tgv3d.jl
```

## Tests

```
julia --project test/runtests.jl [case ...]   # run and check (default: every example with a check.jl)
    --check-only      check existing outputs
    --regen           rewrite ref.txt of the regression checks
    --cores 0-3       cores for mpirun
    --report <case>   pack case, log, source and environment into test/reports/
```

An example with a `check.jl` is a test: small and fast, it is run by `test/runtests.jl`. The others
are larger demonstrations, run by hand. `check.jl` defines `check(datadir)`, returning comparisons with an analytical or published
value (`compare`) or with `ref.txt` (`regress`), and optionally `NP`, the number of processes.

| case | checked against | result |
|---|---|---|
| tgv2d, tgv2d_imp | exact decaying 2D Taylor–Green vortex (explicit, implicit diffusion) | 8e-5 |
| couette | exact linear profile (implicit diffusion in z) | 2e-15 |
| poiseuille | exact parabola and -dp/dx = 12 nu at bulk velocity 1 | 0.2% |
| duct | series solution for the laminar square duct | 0.4% |
| conduction | exact profiles of two tracers (Dirichlet; Neumann with a source) | 1e-15, 6e-5 |
| cavity | lid-driven cavity at Re = 100, Ghia, Ghia & Shin (1982) | 2e-3 |
| heated_cavity | Ra = 1e4, de Vahl Davis (1983): Nusselt number, max velocity | 1.3%, 0.05% |
| tgv3d | Taylor–Green vortex at Re = 1600, regression | 1e-10 |
| restart | n steps vs n/2 + restart + n/2 | bitwise |

## Next steps

- GPU backend.
- Timing on clusters.

This project is at an initial stage and should not be used now for large runs.
