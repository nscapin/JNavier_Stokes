# Components

The core solver advances velocity and pressure only. Everything else (transported scalars, field
outputs, user extensions) is a component: a struct, usually mutable, that subtypes `Component` and
defines methods for the hooks it needs. The `Sim` calls every hook of every component at fixed
points of the run, in the order of `sim.comps`; a hook that is not defined falls back to the no-op
below, so a component only writes what it uses.

The hooks, in the order in which they are called:

| hook                              | when, and what for                                                     |
|:----------------------------------|:-----------------------------------------------------------------------|
| `setup!(c, sim)`                  | after the core setup: allocate, using the grid                         |
| `check(c, sim)`                   | input errors, returned as a vector of messages                         |
| `initial!(c, sim)`                | initial condition of a new run                                         |
| `io_fields(c)`                    | fields saved in and loaded from checkpoints, `name => array`           |
| `bound!(c, sim)`                  | boundary conditions, after `initial!` or after loading a checkpoint    |
| `output!(c, sim, t0, t1, start)`  | outputs; `start = true` at startup, also on restart                    |
| `step_begin!(c, sim)`             | every step, before the Runge-Kutta substeps                            |
| `substep!(c, sim, irk)`           | every substep, before the momentum update (e.g. scalar transport)      |
| `buoyancy(c, sim)`                | Boussinesq body force: `nothing` or `(s, g, beta)`, `g` the gravity vector |
| `step_end!(c, sim)`               | every step, after the substeps                                         |
| `log_step!(c, sim)`               | 0D logs, when the core writes `time.out`                               |
| `max_diffusivity(c)`              | largest diffusivity, for the time-step restriction                     |
| `finalize!(c, sim)`               | end of the run                                                         |

If several components return a body force from `buoyancy`, only the last one in `sim.comps` is used.

```julia
abstract type Component end
```

The defaults: do nothing, report no errors, save no fields, add no body force and no diffusivity.

```julia
setup!(c::Component, sim) = nothing
check(c::Component, sim) = String[]
initial!(c::Component, sim) = nothing
io_fields(c::Component) = Pair{String,Any}[]
bound!(c::Component, sim) = nothing
output!(c::Component, sim, t0, t1, start) = nothing
step_begin!(c::Component, sim) = nothing
substep!(c::Component, sim, irk) = nothing
buoyancy(c::Component, sim) = nothing
step_end!(c::Component, sim) = nothing
log_step!(c::Component, sim) = nothing
max_diffusivity(c::Component) = 0.0
finalize!(c::Component, sim) = nothing
```

## Events

As in Basilisk, an event is a function of the `Sim` run at given steps or times: every `every`
steps, or every `period` of simulated time (then also at the start of a new run). An event is a
component whose `output!` hook runs the function when it is due, so events run after each step,
in the order in which they were added, after the other components.

```julia
struct Event <: Component
    f::Function; every::Int; period::Float64
end

"""
    event(f, sim; every = 0, period = 0.0)

Runs `f(sim)` every `every` steps or every `period` of simulated time.
"""
event(f, sim; every = 0, period = 0.0) = (push!(sim.comps, Event(f, every, period)); sim)

function output!(e::Event, sim, t0, t1, start)
    output_due(sim.istep, e.every, e.period, t0, t1; start, restart = sim.prm.restart) && e.f(sim)
    nothing
end
```


---
Source: [`src/components.jl`](../../src/components.jl)
