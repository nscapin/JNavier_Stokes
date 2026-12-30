# Setting up a case

A case is a Julia program. It builds a `Sim` from keyword arguments, may add events and
components, and runs it:

    using JNavierStokes
    sim = Sim(n = (32, 32, 32), L = (2π, 2π, 2π), ν = 1/1600, init = :taylor_green,
              stop = (t = 5.0,))
    event(sim; every = 10) do sim
        ...
    end
    run!(sim)

Every keyword has a default except the viscosity `ν`. A misspelt keyword is an error. This file defines the boundary conditions, the tracers, and the
translation of the keywords into the `Params` that the solver reads.
## Boundary conditions

A condition on one side is a type, Dirichlet `'D'` or Neumann `'N'`, with a value: the boundary
value or the outward normal derivative. `periodic` couples the two sides of a direction.

```julia
struct Cond
    type::Char; value::Float64
end
dirichlet(v = 0.0) = Cond('D', v)
neumann(v = 0.0) = Cond('N', v)

struct Periodic end
const periodic = Periodic()
```

A side of the flow domain carries one condition per velocity component and one for the pressure.
The usual ones have names:

- `wall(u = (ux, uy, uz))`: no slip, the wall moving with velocity `u` (at rest by default);
  the pressure has zero normal derivative;
- `slip()`: no flow through the side, zero normal derivative of the tangential components and
  of the pressure;
- `outflow()`: zero normal derivative of the velocity, zero pressure;
- `side(u = (cu, cv, cw), p = cp)`: any other combination.

The velocity and pressure conditions of a side must be compatible (Dirichlet on the normal
velocity goes with Neumann on the pressure and the reverse); `check_input` verifies it.

```julia
struct Side
    u::NTuple{3,Cond}; p::Cond
end
struct Slip end

side(; u, p) = Side(Tuple(u), p)
wall(; u = (0.0, 0.0, 0.0)) = Side(dirichlet.(Tuple(u)), neumann())
slip() = Slip()
outflow() = Side((neumann(), neumann(), neumann()), dirichlet())

resolve(s::Side, d) = s
resolve(::Slip, d) = Side(ntuple(c -> c == d ? dirichlet() : neumann(), 3), neumann())
```

The keyword `bc` lists the non-periodic directions, `bc = (z = wall(),)` or with two different
sides, lower then upper, `bc = (z = (wall(), wall(u = (1, 0, 0))),)`. Directions not listed are
periodic. `flow_bc` turns this into arrays of types and values indexed by side (1 lower, 2
upper), direction and, for the velocity, component.

```julia
direction(k) = k === :x ? 1 : k === :y ? 2 : k === :z ? 3 : error("boundary direction must be x, y or z, not $k")
sides(s) = s isa Tuple ? s : (s, s)

function flow_bc(bc)
    ut, uv = fill('P', 2, 3, 3), zeros(2, 3, 3)
    pt, pv = fill('P', 2, 3), zeros(2, 3)
    for (k, spec) in pairs(bc), (ib, s) in enumerate(sides(spec))
        s isa Periodic && continue
        d = direction(k)
        s = resolve(s, d)
        for c in 1:3
            ut[ib, d, c], uv[ib, d, c] = s.u[c].type, s.u[c].value
        end
        pt[ib, d], pv[ib, d] = s.p.type, s.p.value
    end
    ut, uv, pt, pv
end
```

The same for a tracer, with one condition per side.

```julia
function scalar_bc(bc)
    t, v = fill('P', 2, 3), zeros(2, 3)
    for (k, spec) in pairs(bc), (ib, s) in enumerate(sides(spec))
        s isa Periodic || ((t[ib, direction(k)], v[ib, direction(k)]) = (s.type, s.value))
    end
    t, v
end
```

## Tracers

A transported scalar (see `scalars.jl`): diffusivity `κ`, initial profile, boundary conditions in
the form above, a constant source and, optionally, a volume average kept fixed by a uniform
forcing (`mean`). The initial profiles are `:zero`, `:uniform` (the mean of the two $z$ boundary
values, or `mean`), `:linear` (between the $z$ boundary values), `:linear_x` (between the $x$
boundary values) and `:boundary_layer`.

```julia
Base.@kwdef struct Tracer
    κ::Float64
    init::Symbol = :zero
    bc::NamedTuple = (;)
    source::Float64 = 0.0
    mean::Union{Nothing,Float64} = nothing
end
```

## Parameters

What the solver reads. Boundary conditions are stored as arrays (see `flow_bc`); the stopping
criteria are a number of steps, a simulated time and a wall-clock time in hours, any of which may
be infinite; `pencil` is the direction that is not split among the MPI tasks.

```julia
Base.@kwdef struct Params
    n::NTuple{3,Int}; L::NTuple{3,Float64}
    stretch::Symbol; stretch_factor::Float64
    ν::Float64
    cfl::Float64; dt_cap::Float64; dt_fixed::Float64; check_every::Int
    init::Symbol; along::Int; half::Bool; perturb::Bool
    stop_steps::Int; stop_time::Float64; stop_hours::Float64
    restart::Bool
    save_every::Int; save_period::Float64; save_keep::Int; save_overwrite::Bool; saving::Bool
    log_every::Int; log_period::Float64
    ubc::Array{Char,3}; ubc_val::Array{Float64,3}; pbc::Matrix{Char}; pbc_val::Matrix{Float64}
    body_force::NTuple{3,Float64}; bulk::NTuple{3,Bool}; bulk_velocity::NTuple{3,Float64}; wall_shear::Bool
    gravity::NTuple{3,Float64}; nscal::Int
    ranks::NTuple{2,Int}; pencil::Int
    implicit::Bool; implicit_z::Bool
    verbose::Bool; timing::Bool; check_divergence::Bool
end
```

## The keywords

| keyword | meaning | default |
|:--|:--|:--|
| `n`, `L` | cells and domain size in $x$, $y$, $z$ | `(64, 64, 64)`, `(1, 1, 1)` |
| `stretch` | $z$ stretching: `(:walls, a)`, `(:bottom, a)`, `(:top, a)`, `(:centre, a)` or `:natural` (see `grid.jl`) | uniform |
| `ν` | kinematic viscosity | required |
| `bc` | boundary conditions, see above | periodic |
| `init` | initial velocity, see `initial.jl` | `:rest` |
| `along`, `half` | streamwise direction of the initial profile; half channel (symmetry at the upper side) | `:x`, `false` |
| `perturb` | cross-stream Taylor-Green perturbation for wall turbulence | `false` |
| `body_force`, `gravity` | uniform body force; gravity for the Boussinesq term | zero |
| `bulk_velocity` | directions held at constant flow rate, e.g. `(x = 1.0,)` | none |
| `bulk_forcing` | `:mean` (bulk-mean correction) or `:wall_shear` (see `forcing.jl`) | `:mean` |
| `implicit` | implicit diffusion: `:none`, `:all` or `:z` | `:none` |
| `cfl`, `dt`, `dt_max` | CFL number; fixed time step; cap of the time step | `0.95`, none, none |
| `check_every` | steps between time-step updates and divergence checks | `10` |
| `stop` | any of `t` (time), `steps`, `hours` (wall clock) | required |
| `restart` | start from the checkpoint in `datadir` | `false` |
| `checkpoint` | `(every = steps, period = time, keep = slots, overwrite = true)`; `nothing`: none | at the end only |
| `log_every`, `log_period` | interval of `time.out` and `forcing.out`, in steps or time | `10`, `0` |
| `ranks`, `pencil` | MPI tasks along the two split directions (`(0, 0)`: automatic); direction not split | `(0, 0)`, `:x` |
| `verbose`, `timing` | build information at the start; time per step | `true` |
| `check_divergence` | stop when the divergence exceeds round-off | `true` |

```julia
function params(; n = (64, 64, 64), L = (1.0, 1.0, 1.0), stretch = nothing, ν, bc = (;),
                init = :rest, along = :x, half = false, perturb = false,
                body_force = (0.0, 0.0, 0.0), gravity = (0.0, 0.0, 0.0), bulk_velocity = (;), bulk_forcing = :mean,
                implicit = :none, cfl = 0.95, dt = nothing, dt_max = Inf, check_every = 10,
                stop = (;), restart = false, checkpoint = (;), log_every = 10, log_period = 0.0,
                ranks = (0, 0), pencil = :x, verbose = true, timing = true, check_divergence = true, nscal = 0,
                unknown...)
    isempty(unknown) || error("unknown keyword(s): ", join(keys(unknown), ", "))
    kind, a = stretch === nothing ? (:walls, 0.0) : stretch === :natural ? (:natural, 0.0) : stretch
    kind in (:walls, :bottom, :top, :centre, :natural) || error("unknown stretching $kind")
    implicit in (:none, :all, :z) || error("implicit must be :none, :all or :z, not $implicit")
    bulk_forcing in (:mean, :wall_shear) || error("bulk_forcing must be :mean or :wall_shear, not $bulk_forcing")
    keys(stop) ⊆ (:t, :steps, :hours) || error("stop takes t, steps and hours, not $(keys(stop))")
    cp = checkpoint === nothing ? (every = 0, period = 0.0) : checkpoint
    keys(cp) ⊆ (:every, :period, :keep, :overwrite) || error("checkpoint takes every, period, keep and overwrite")
    ut, uv, pt, pv = flow_bc(bc)
    Params(; n = Tuple(n), L = Float64.(Tuple(L)), stretch = kind, stretch_factor = a, ν,
           cfl, dt_cap = dt_max, dt_fixed = dt === nothing ? -1.0 : dt, check_every,
           init, along = direction(along), half, perturb,
           stop_steps = get(stop, :steps, typemax(Int)), stop_time = get(stop, :t, Inf), stop_hours = get(stop, :hours, Inf),
           restart, save_every = get(cp, :every, 0), save_period = get(cp, :period, 0.0), save_keep = get(cp, :keep, 0),
           save_overwrite = get(cp, :overwrite, true), saving = checkpoint !== nothing,
           log_every, log_period, ubc = ut, ubc_val = uv, pbc = pt, pbc_val = pv,
           body_force = Float64.(Tuple(body_force)), gravity = Float64.(Tuple(gravity)),
           bulk = ntuple(d -> haskey(bulk_velocity, (:x, :y, :z)[d]), 3),
           bulk_velocity = ntuple(d -> Float64(get(bulk_velocity, (:x, :y, :z)[d], 0.0)), 3),
           wall_shear = bulk_forcing === :wall_shear, nscal,
           ranks = Tuple(ranks), pencil = direction(pencil),
           implicit = implicit !== :none, implicit_z = implicit === :z,
           verbose, timing, check_divergence)
end
```


---
Source: [`src/setup.jl`](../../src/setup.jl)
