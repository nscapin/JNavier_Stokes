# JNavierStokes

Incompressible Navier–Stokes solver in Julia on structured grids: 
channels, ducts, cavities, boundary layers, and periodic boxes, with optional transported scalars and
Boussinesq buoyancy. Runs on CPUs with MPI; the GPU path is planned.

The numerics are taken from [CaNS](https://github.com/CaNS-World/CaNS) (P. Costa). The structure
(components, cases with their own checks, bug reports) follows [Basilisk](http://basilisk.fr)
(S. Popinet). See [LICENSE](LICENSE).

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
  stencils as point kernels (ParallelStencil kept for the GPU backend).

## Structure

The two parents are combined like this:

| from CaNS | from Basilisk |
|---|---|
| one fixed time step, always in the same order | features added as components that hook into that step |
| plain namelist input, one group per feature | each component reads its own group, with defaults |
| well-defined input and output files | outputs declared in lists that a case script can edit |
| | every case is a folder with its own check; one command runs them all |
| | one command packs a failing run for a bug report |

No global state: a run is a `Sim` object holding parameters, grid, solvers, fields, components and
clock, so several runs can share one process.

**Components** (`src/components.jl`) are structs that implement only the hooks they need, at fixed
points of the step:

```
setup!  check  initial!  io_fields  bound!  output!
step_begin!  substep!  buoyancy  step_end!  log_step!  max_diffusivity  finalize!
```

Scalars (`src/scalars.jl`) and field output (`src/output.jl`) are components themselves. Fields
listed by `io_fields` go into checkpoints automatically.

**Input.** Each component reads its own namelist group with `param(nml, group, key, default)`.
A key that nobody reads is an error. Adding a feature therefore adds a group, and existing inputs
stay valid.

**A case script** (optional `run.jl` in the case folder):

```julia
using JNavierStokes
struct Probe <: Component; io::IO end
JNavierStokes.log_step!(c::Probe, sim) = println(c.io, sim.time, " ", sim.dt)

out = Output()                                        # default outputs
push!(out.profiles, Profile("umean_y", s -> s.u, 2, :c))
run!(Sim("input.nml"; components = [Probe(open("probe.out", "w"))], output = out))
```

## Layout

```
src/            solver: grid, poisson, kernels, bc, io, sim; components: scalars, forcing, output
bin/jns.jl      julia --project bin/jns.jl input.nml
cases/<name>/   input.nml, check.jl (and optionally run.jl, ref.txt)
test/           runtests.jl (runner), Checks.jl (helpers for check.jl)
```

Run a case with MPI:

```
mpirun -n 4 julia --project bin/jns.jl input.nml
```

## Tests

```
julia --project test/runtests.jl [case ...]   # run and check (default: all cases)
    --check-only      check existing outputs
    --regen           rewrite ref.txt of the regression checks
    --cores 0-3       cores for mpirun
    --report <case>   pack input, log, source and environment into test/reports/
```

A case's `check.jl` defines `check(datadir)`, returning comparisons with an analytical or published
value (`compare`) or with `ref.txt` (`regress`), and optionally `NP`, the number of processes.

| case | checked against | result |
|---|---|---|
| tgv2d, tgv2d_imp | exact decaying 2D Taylor–Green vortex (explicit, implicit diffusion) | 8e-5 |
| couette | exact linear profile (implicit diffusion in z) | 2e-15 |
| poiseuille | exact parabola and -dp/dx = 12 nu at bulk velocity 1 | 0.2% |
| duct | series solution for the laminar square duct | 0.4% |
| conduction | exact profiles of two scalars (Dirichlet; Neumann with a source) | 1e-15, 6e-5 |
| cavity | lid-driven cavity at Re = 100, Ghia, Ghia & Shin (1982) | 2e-3 |
| heated_cavity | Ra = 1e4, de Vahl Davis (1983): Nusselt number, max velocity | 1.3%, 0.05% |
| tgv3d | Taylor–Green vortex at Re = 1600, regression | 1e-10 |
| restart | n steps vs n/2 + restart + n/2 | bitwise |

## Status (2026-12-30)

Verified against CaNS run side by side on the same inputs, fields equal to round-off (~1e-14):

- velocity and pressure for every boundary-condition family, with explicit, implicit and
  z-implicit diffusion, on 1 and 4 processes;
- scalars, scalar forcing and sources, Boussinesq buoyancy, scalar initial conditions;
- constant bulk velocity and wall-shear forcing;
- checkpoints and restart, in both directions between the two codes and across process layouts.

Not verified yet: profile/slice/3D output files and their time-based periods, the natural-grid
option, y-pencil layouts (z-pencils checked on one case).

Not available: the parallel tridiagonal (z-decomposed) Poisson variant, and decompositions that
do not divide the grid evenly.

Next: GPU backend (CUDA), transposes performance, timing on clusters.
