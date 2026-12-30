# components extend the core solver at fixed points of the time step; a component is a
# (mutable) struct with methods for the hooks it needs, all others default to no-ops.
# Order of the calls in a run:
#   setup!(c, sim)              read its own input (param(sim.nml, ...)), allocate; after the core setup
#   check(c, sim)               input errors, as a vector of messages
#   initial!(c, sim)            initial condition (new run)
#   io_fields(c)                fields saved in / loaded from checkpoints, name => array
#   bound!(c, sim)              boundary conditions, after initial! or the restart
#   output!(c, sim, t0, t1, start)  outputs; start = true at startup (also on restart)
#   step_begin!(c, sim)         every step, before the Runge-Kutta substeps
#   substep!(c, sim, irk)       every substep, before the momentum update (e.g., scalar transport)
#   buoyancy(c, sim)            body force for the momentum update: nothing or (s, gx, gy, gz, beta)
#   step_end!(c, sim)           every step, after the substeps
#   log_step!(c, sim)              0D logs, when the core writes time.out
#   max_diffusivity(c)          for the time-step restriction
#   finalize!(c, sim)

abstract type Component end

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
