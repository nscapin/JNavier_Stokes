# JNavierStokes

A solver for the incompressible Navier-Stokes equations

$$ \partial_t \mathbf{u} + \nabla\cdot(\mathbf{u}\mathbf{u}) = -\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}, \qquad \nabla\cdot\mathbf{u} = 0 $$

on a staggered grid (velocity components on the cell faces, pressure and scalars at the cell
centres), uniform in $x$ and $y$ and possibly stretched in $z$. The time integration is a
three-stage Runge-Kutta scheme with a pressure projection at every stage; diffusion is explicit or
implicit. The pressure Poisson equation is solved with FFTs or cosine/sine transforms in $x$ and $y$
(depending on the boundary conditions) and a tridiagonal solve in $z$.

The domain is split in pencils over MPI tasks (ImplicitGlobalGrid for the halo exchanges,
PencilArrays for the transposes of the Poisson solver). The loops over the grid are written with the
`@foreach` macros of `stencil.jl`, threaded over the outer loops. All fields are 3D `Float64` arrays
with one ghost layer.

```julia
module JNavierStokes

using MPI, ImplicitGlobalGrid, ParallelStencil, PencilArrays, FFTW, Printf
import PencilArrays: transpose!

@init_parallel_stencil(Threads, Float64, 3, inbounds = true)
```

The files in the order of their dependencies: setup and loop macros first, then grid, solvers and
kernels, the components, and last the `Sim` object that ties them together and its C interface.

```julia
include("setup.jl")
include("stencil.jl")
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
include("input_checks.jl")
include("sim.jl")
include("capi.jl")

export Sim, run!, run_case, step!, start!, advance!, finish!, event, Component, BC, boundary!, Output, Profile, Slice, Field3d
export Tracer, periodic, wall, slip, outflow, side, dirichlet, neumann
export @foreach, @foreach_dimension, @foreach_face, foreach_boundary, interior, dim_x, dim_y, dim_z, e_x, e_y, e_z

end
```


---
Source: [`src/JNavierStokes.jl`](../../src/JNavierStokes.jl)
