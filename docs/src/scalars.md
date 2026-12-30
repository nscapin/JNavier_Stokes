# Transported scalars

`nscal` passive or active scalars $s$, cell centred, read from the `&scalar` group of the input.
Each obeys
$$ \frac{\partial s}{\partial t} + \nabla\cdot(\mathbf u s) = \alpha \nabla^2 s + Q + f(t), $$
with diffusivity $\alpha$ (`alphai` is its inverse), a constant source $Q$ (`ssource`) and, for a
forced scalar, a uniform $f$ that keeps the volume average at `scalf`. With
`is_boussinesq_buoyancy` the first scalar drives the flow through the Boussinesq body force
$-\beta\,\mathbf g\, s_1$ in the momentum equation.

The scalars are a component: the core solver calls the hooks below at fixed points of the run
(see components.jl), so the momentum solver needs no knowledge of them beyond `buoyancy`.
One scalar: the field, the advection-diffusion right-hand sides of the current and previous
substage (`ds`, `dso`), the diffusion term treated implicitly (`dsd`, only with implicit
diffusion), its parameters, the forcing of the current substage `f` and its Helmholtz solver.

```julia
mutable struct Scalar
    val::Any; ds::Any; dso::Any; dsd::Any
    alpha::Float64; ini::String
    bc::BC
    source::Float64; is_forced::Bool; scalf::Float64
    f::Float64
    solver::Any
end
```

`fs` accumulates the forcing of each scalar over a time step, for the output.

```julia
Base.@kwdef mutable struct Scalars <: Component
    s::Vector{Scalar} = Scalar[]
    beta::Float64 = 0.0
    is_boussinesq_buoyancy::Bool = false
    fs::Vector{Float64} = Float64[]
end
```

## Setup and checks

Arrays of the namelist with one entry per scalar; the boundary conditions `cbcscal`, `bcscal`
have the layout of `cbcvel` (side $0:1$, direction, scalar). With implicit diffusion each
scalar gets its own Helmholtz solver, cell centred in all three directions.

```julia
function setup!(c::Scalars, sim)
    prm, nml, g = sim.prm, sim.nml, sim.g
    ns = prm.nscal
    get(k, v, lb...) = param(nml, "scalar", k, v, lb...)
    alphai = get("alphai", fill(1000.0, ns))
    iniscal = get("iniscal", fill("zer", ns))
    cbc = get("cbcscal", fill('P', 2, 3, ns), (0, 1, 1))
    bc = get("bcscal", zeros(2, 3, ns), (0, 1, 1))
    ssource = get("ssource", zeros(ns))
    sforced = get("is_sforced", fill(false, ns))
    scalf = get("scalf", zeros(ns))
    c.beta = get("beta", 0.0)
    c.is_boussinesq_buoyancy = get("is_boussinesq_buoyancy", false)
    sz = g.n .+ 2
    imp = prm.is_impdiff
    c.s = [Scalar(@zeros(sz...), @zeros(sz...), @zeros(sz...), imp ? @zeros(sz...) : nothing,
                  alphai[i]^(-1), iniscal[i], BC(cbc[:, :, i], bc[:, :, i]), ssource[i], sforced[i], scalf[i], 0.0,
                  imp ? Solver(sim.pw, g.ng, g.hl, g.hzc_glob, g.hzf_glob, cbc[:, :, i], bc[:, :, i], ('c', 'c', 'c')) : nothing)
           for i in 1:ns]
    c.fs = zeros(ns)
end
```

The periodic directions must be the same as for the pressure. With implicit diffusion in 3D, the $x$ and $y$ boundary
conditions must be among the pairs the Helmholtz solver handles. A single point along $z$ needs
periodic scalars there.

```julia
function check(c::Scalars, sim)
    prm = sim.prm
    err = String[]
    c.is_boussinesq_buoyancy && isempty(c.s) && push!(err, "`is_boussinesq_buoyancy = T` requires `nscal > 0`.")
    for s in c.s, d in 1:3
        all((s.bc.type[:, d] .== 'P') .== (prm.cbcpre[:, d] .== 'P')) ||
            push!(err, "velocity and scalar periodic BCs must match pressure BCs in every direction.")
    end
    if prm.is_impdiff && !prm.is_impdiff_1d
        all(s.bc.type[1, d]*s.bc.type[2, d] in ("PP", "ND", "DN", "NN", "DD") for s in c.s, d in 1:2) ||
            push!(err, "scalar BCs along x or y not valid.")
    end
    prm.ng[3] == 1 && prm.cbcpre[1, 3]*prm.cbcpre[2, 3] == "PP" && !all(s.bc.type[i, 3] == 'P' for s in c.s, i in 1:2) &&
        push!(err, "unsupported one-point Z configuration; use periodic BCs for all fields.")
    unique(err)
end
```

## Hooks

Initial fields, checkpoint fields `s_001`, `s_002`, ..., boundary conditions, and the largest
diffusivity for the viscous time-step limit.

```julia
initial!(c::Scalars, sim) = foreach(s -> init_scalar!(s.val, s.ini, s.bc.value, s.alpha, s.is_forced, s.scalf, sim.g), c.s)
io_fields(c::Scalars) = [@sprintf("s_%03d", i) => s.val for (i, s) in enumerate(c.s)]
bound!(c::Scalars, sim) = foreach(s -> boundary!(sim.g, s.val => s.bc), c.s)
max_diffusivity(c::Scalars) = isempty(c.s) ? 0.0 : maximum(s.alpha for s in c.s)
step_begin!(c::Scalars, sim) = fill!(c.fs, 0.0)
```

One Runge-Kutta substage, called before the momentum update, which then takes the buoyancy
from the updated scalar. With the substage weights $\gamma$, $\rho$,
$$ s^{*} = s + \gamma\Delta t\, R(s) + \rho\Delta t\, R(s^o) + (\gamma + \rho)\Delta t\,(Q + D), $$
where $R$ is advection plus the explicit diffusion and $D$ the diffusion treated implicitly
(zero in the explicit scheme). The forcing is the bulk-mean correction
$f = s_\text{target} - \langle s^* \rangle$. With implicit diffusion, half of $D$ is removed and
$(1 - \tfrac12\alpha(\gamma + \rho)\Delta t\,\nabla^2) s = s^*$ is solved (Crank-Nicolson; along
$z$ only with `is_impdiff_1d`).

```julia
function substep!(c::Scalars, sim, irk)
    g, prm = sim.g, sim.prm
    c1, c2 = RK3[irk]
    dt = sim.dt
    f1, f2 = c1*dt, c2*dt
    f12 = f1 + f2
    dts = (c1 + c2)*dt
    imp, oned = prm.is_impdiff, prm.is_impdiff_1d
    mode = !imp ? Val(:exp) : oned ? Val(:imp1d) : Val(:imp)
    ri = interior(g)
    m = Metric(g)
    for (i, s) in enumerate(c.s)
        scalar_rhs!(s.ds, s.dsd, sim.u, s.val, m, s.alpha, mode, ri)
        scalar_stage!(s.val, s.ds, s.dso, s.dsd, f1, f2, f12, s.source, Val(imp), ri)
        s.ds, s.dso = s.dso, s.ds
        s.is_forced && (s.f = s.scalf - bulk_mean(s.val, g.vol_f, g))
        imp && helmholtz_rhs_scalar!(s.val, s.dsd, f12, ri)
        s.is_forced && add_const!(s.val, s.f, ri)
        c.fs[i] += s.f
        imp && solve_helmholtz!(s.solver, g, s.val, -0.5*s.alpha*dts, oned)
        boundary!(g, s.val => s.bc)
    end
end
```

Body force for the momentum update: the first scalar, the gravity vector and $\beta$.

```julia
function buoyancy(c::Scalars, sim)
    c.is_boussinesq_buoyancy || return nothing
    (c.s[1].val, sim.prm.gacc, c.beta)
end

# forcing per unit time over the step
step_end!(c::Scalars, sim) = (c.fs .*= sim.dti)
```

A row in `forcing_s_###.out` for every forced scalar or scalar with a source, each time the core
writes `time.out`: time, forcing and bulk mean. For an unforced scalar `fs .= source` overwrites every entry of `fs`,
not only its own; this is intentional and keeps the output files compatible.

```julia
function log_step!(c::Scalars, sim)
    for (i, s) in enumerate(c.s)
        s.is_forced || abs(s.source) > 0 || continue
        m = bulk_mean(s.val, sim.g.vol_f, sim.g)
        s.is_forced || (c.fs .= s.source)
        append_row(sim.g.comm, joinpath(sim.datadir, @sprintf("forcing_s_%03d.out", i)), (sim.time, c.fs[i], m))
    end
end
```


---
Source: [`src/scalars.jl`](../../src/scalars.jl)
