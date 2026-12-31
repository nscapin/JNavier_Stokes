# # The simulation
#
# A `Sim` holds the whole state of a run: parameters, grid, Poisson and Helmholtz solvers, fields, the
# list of components and the counters of the time loop. The solver keeps no state in global
# variables (ImplicitGlobalGrid holds its own grid state, so a process runs one `Sim` at a time).
# Several runs can follow one another in the same Julia session.
#
# A run is `start!` (initial condition or checkpoint), repeated `advance!` (one time step with its
# checks, logs, outputs and checkpoints) until it returns `true`, and `finish!`. `run!` does the three;
# the C interface calls them one at a time so that the driver can act between steps.
#
# ## Time integration
#
# Each step is three stages of a low-storage Runge-Kutta scheme. At stage $k$, with
# coefficients $(\gamma_k, \rho_k)$ and $\alpha_k = \gamma_k + \rho_k$,
#
# $$ \mathbf{u}^* = \mathbf{u}^{k-1} + \Delta t\,(\gamma_k \mathbf{R}^{k-1} + \rho_k \mathbf{R}^{k-2}) + \alpha_k \Delta t\,(\mathbf{f} - \nabla p^{k-1}), $$
#
# where $\mathbf{R}$ holds advection and diffusion (or only the explicit part of them). The predicted
# velocity is then made divergence-free with a pressure correction $\phi$,
#
# $$ \nabla^2 \phi = \frac{\nabla\cdot\mathbf{u}^*}{\alpha_k \Delta t}, \qquad \mathbf{u}^k = \mathbf{u}^* - \alpha_k \Delta t\, \nabla\phi, \qquad p^k = p^{k-1} + \phi. $$
#
# With implicit diffusion the viscous term is split evenly between the old and the new velocity
# (Crank-Nicolson within each stage): $\mathbf{u}^*$ solves a Helmholtz equation
# $(1 - \tfrac12 \nu \alpha_k \Delta t \nabla^2)\mathbf{u}^* = \dots$ and the pressure update gains the term
# $-\tfrac12 \nu \alpha_k \Delta t \nabla^2 \phi$. With `implicit = :z` only the $z$ diffusion is
# implicit.
#
# `RK3` lists $(\gamma_k, \rho_k)$. `SMALL` is the largest divergence accepted by the periodic check.

const RK3 = ((32/60, 0.0), (25/60, -17/60), (45/60, -25/60))
const SMALL = eps()*10.0^7                       # epsilon*10^(precision/2)

# The state. `ps` is the pressure solver, `sv` the three Helmholtz solvers (or `nothing`), `ws` the
# wall-stress forcing when the flow is driven at constant wall shear. `wtime0` is the wall time at the
# construction, used by the wall-clock stopping criterion; `kill` marks a run stopped by the
# divergence check.

mutable struct Sim
    prm::Params
    g::Grid; pw::PencilWork; ps::Solver; sv::Any
    u::Any; p::Any; phi::Any                 # velocity (x, y, z), pressure, pressure correction
    rhs::Any; rhs0::Any; dif::Any            # explicit terms (this and previous stage), implicit diffusion
    comps::Vector{Component}
    ws::Union{Nothing,WallStress}
    istep::Int; time::Float64; dt::Float64; dti::Float64; dt_cfl::Float64
    dxmin::Float64; alpha_max::Float64
    gradp::NTuple{3,Float64}
    datadir::String; savecounter::Int; wtime0::Float64; kill::Bool
    done::Bool; twall::Float64; nwall::Int   # loop finished; wall time summed over nwall steps
end

# Short helpers: the velocity components paired with their boundary conditions (the form taken by
# `boundary!`), the array of scalar `i`, and printing from the master task only.

velocity(sim) = (sim.u.x => sim.g.bc_vel[1], sim.u.y => sim.g.bc_vel[2], sim.u.z => sim.g.bc_vel[3])
scalar(sim, i) = first(c for c in sim.comps if c isa Scalars).s[i].val
say(sim, x...) = ismaster(sim.g.comm) && println(x...)

# ## Setup
#
# The constructor turns the keywords into `Params` (see `setup.jl`), builds the grid and the pencil
# decomposition, the pressure solver and, with implicit diffusion, one Helmholtz solver per velocity
# component (each with its own staggering and boundary conditions). The pressure problem is singular,
# defined up to a constant, when no pressure boundary is Dirichlet. Without implicit diffusion `dif` is
# the same array as `rhs`. The components (tracers first, then the user ones, then the outputs) are set
# up after the core, so that they can use the grid. The checks of the core and of the components are
# collected and reported together.
#
# `COMM` is the communicator used when none is given; the C interface sets it before running a
# setup file.

const COMM = Ref{Any}(nothing)

"""
    Sim(; ν, n, L, bc, init, stop, ..., tracers = Tracer[], boussinesq = nothing,
        components = Component[], output = Output(), datadir = "data", comm = MPI.COMM_WORLD, mem = Array)

Sets up grid, solvers and fields from the keywords listed in `setup.jl`. `tracers` are transported
scalars, the first one driving the flow with `boussinesq = β`; `components` are user extensions,
`output` the field outputs (`nothing`: none). `mem` is the array type of the fields, `Array` on the
CPU (`CuArray`, `ROCArray` on GPUs); the `@foreach` kernels run where the fields are.
"""
function Sim(; tracers = Tracer[], boussinesq = nothing, components = Component[], output = Output(),
             datadir = "data", comm = nothing, mem = Array, kw...)
    MPI.Initialized() || MPI.Init()
    comm = something(comm, COMM[], MPI.COMM_WORLD)
    wtime0 = MPI.Wtime()
    prm = params(; nscal = length(tracers), kw...)
    set_memory!(mem)
    g = Grid(prm, comm)
    set_device!()
    prm.implicit && any(g.n[d] == 1 && g.ng[d] > 1 for d in 1:3) &&
        error("implicit diffusion needs at least 2 points per task along decomposed directions")
    pw = PencilWork(g.topo, g.ng, g.pencil_dir)
    range_local(pencil((pw.px, pw.py, pw.pz)[g.pencil_dir])) == ntuple(d -> g.lo[d]:g.hi[d], 3) ||
        error("pencil/halo layout mismatch")
    ps = Solver(pw, g.ng, g.hl, g.hzc_glob, g.hzf_glob, prm.pbc, prm.pbc_val, ('c', 'c', 'c'); singular = all(prm.pbc .!= 'D'))
    cfs = (('f', 'c', 'c'), ('c', 'f', 'c'), ('c', 'c', 'f'))
    sv = prm.implicit ? ntuple(c -> Solver(pw, g.ng, g.hl, g.hzc_glob, g.hzf_glob, prm.ubc[:, :, c], prm.ubc_val[:, :, c], cfs[c]), 3) :
                          nothing
    sz = g.n .+ 2
    z() = zerofield(sz)
    vec() = (x = z(), y = z(), z = z())
    u, rhs, rhs0 = vec(), vec(), vec()
    dif = prm.implicit ? vec() : rhs
    comps = Component[]
    isempty(tracers) && boussinesq === nothing || push!(comps, Scalars(; tracers = collect(Tracer, tracers), boussinesq))
    append!(comps, components)
    output === nothing || push!(comps, output)
    sim = Sim(prm, g, pw, ps, sv, u, z(), z(), rhs, rhs0, dif, comps,
              prm.wall_shear ? WallStress() : nothing,
              0, 0.0, 0.0, 0.0, 0.0, min_spacing(g, prm.implicit_z), 0.0, (0.0, 0.0, 0.0), datadir, 0, wtime0, false, false, 0.0, 0)
    ismaster(g.comm) && mkpath(datadir)          # the components may open files in setup!
    MPI.Barrier(g.comm)
    foreach(c -> setup!(c, sim), comps)
    err = vcat(check_input(prm, g), (check(c, sim) for c in comps)...)
    isempty(err) || error(join(("ERROR: " * e for e in unique(err)), "\n"))
    sim.alpha_max = maximum((max_diffusivity(c) for c in comps); init = 0.0)
    sim
end

# The fields of a checkpoint, in order: velocity, pressure, then those of the components. The same list
# serves the restart and the C interface.

io_vars(sim) = vcat(["u" => sim.u.x, "v" => sim.u.y, "w" => sim.u.z, "p" => sim.p], (io_fields(c) for c in sim.comps)...)

# Time step: the stability limit `dt_cfl` of `dt_max` (advection, and diffusion unless it is implicit
# in all directions) times `cfl`, capped at the `dt_max` of the setup; or the fixed `dt` if given. It is
# recomputed only at the checks every `check_every` steps.

function set_dt!(sim)
    prm = sim.prm
    sim.dt_cfl = dt_max(sim.g, prm.ν, sim.alpha_max, sim.dxmin, sim.u;
                       imp3d = prm.implicit && !prm.implicit_z)
    sim.dt = prm.dt_fixed > 0 ? prm.dt_fixed : min(prm.cfl*sim.dt_cfl, prm.dt_cap)
    sim.dti = 1/sim.dt
    say(sim, " dt_cfl = ", sim.dt_cfl, " dt = ", sim.dt)
end

# ## Start
#
# Initial condition or checkpoint, boundary conditions, startup outputs and the first time step. On
# restart all the checkpoint files must come from the same save (same time and step). With rotating
# checkpoints the save counter is recovered from the name of the file that `fld_u.bin` points to
# (`fld_0003_u.bin` gives 3), so that the next save overwrites the oldest slot. After a restart the
# boundary conditions keep the face-normal velocity at the boundaries as read (`keep_norm`).

function start!(sim)
    prm, g = sim.prm, sim.g
    if prm.verbose
        say(sim, " *** JNavierStokes build information ***")
        say(sim, " Julia version: ", VERSION, ", threads: ", Threads.nthreads())
        say(sim, " MPI version: ", strip(MPI.Get_library_version()))
        say(sim, "")
    end
    say(sim, " *** Beginning of simulation ***")
    ismaster(g.comm) && (mkpath(sim.datadir); save_grid(g, sim.datadir))
    MPI.Barrier(g.comm)
    if !prm.restart
        sim.istep, sim.time = 0, 0.0
        init_velocity!(sim.u..., sim.p, prm, g)
        foreach(c -> initial!(c, sim), sim.comps)
        say(sim, " *** Initial condition successfully set ***")
    else
        for (q, (name, A)) in enumerate(io_vars(sim))
            t, i = read_field!(A, joinpath(sim.datadir, "fld_$name.bin"), g)
            q > 1 && (i != sim.istep || t != sim.time) &&
                error("checkpoint files from different saves: fld_$name.bin at step $i, expected $(sim.istep)")
            sim.time, sim.istep = t, i
        end
        say(sim, " *** Checkpoint loaded at time = ", sim.time, " time step = ", sim.istep, ". ***")
        if prm.save_overwrite && prm.save_keep > 0
            c = 0
            if ismaster(g.comm)
                lnk = joinpath(sim.datadir, "fld_u.bin")
                c = something(islink(lnk) ? tryparse(Int, readlink(lnk)[5:min(8, end)]) : nothing, 0)
            end
            sim.savecounter = MPI.Bcast(c, 0, g.comm)
        end
    end
    boundary!(g, velocity(sim)...; keep_norm = prm.restart)
    boundary!(g, sim.p => g.bc_p; lower = false)
    foreach(c -> bound!(c, sim), sim.comps)
    foreach(c -> output!(c, sim, sim.time, sim.time, true), sim.comps)
    set_dt!(sim)
end

# ## One time step
#
# The time and step counter are advanced first, so the components see the new time during the
# substeps. In each stage the components (e.g. scalars) update first, so the buoyancy uses the scalar
# of the current stage; with wall-shear forcing the wall stresses are measured; then the momentum
# right-hand side, the Runge-Kutta update with pressure gradient, body force and buoyancy, the
# bulk-velocity forcing (added to the right-hand side of the Helmholtz equation with implicit
# diffusion, or as a constant afterwards), and the projection. `rhs` and `rhs0` swap roles at every
# stage, so that the explicit terms of the previous stage are kept without a copy. The forcing of the
# three stages is summed in `gradp`, which divided by $\Delta t$ gives the mean pressure gradient
# written in `forcing.out`.

function step!(sim)
    prm, g = sim.prm, sim.g
    r = interior(g); rall = ntuple(d -> 1:g.n[d]+2, 3)
    m = Metric(g)
    imp, oned = prm.implicit, prm.implicit_z
    mode = !imp ? Val(:exp) : oned ? Val(:imp1d) : Val(:imp)
    forced_rk = prm.bulk .& !prm.wall_shear
    visc, dt, u = prm.ν, sim.dt, sim.u
    sim.istep += 1
    sim.time += dt
    gradp = (0.0, 0.0, 0.0)
    foreach(c -> step_begin!(c, sim), sim.comps)
    for (irk, (c1, c2)) in enumerate(RK3)
        f1, f2 = c1*dt, c2*dt
        f12 = f1 + f2
        dts = (c1 + c2)*dt
        alpha = -0.5*visc*dts
        foreach(c -> substep!(c, sim, irk), sim.comps)
        if sim.ws !== nothing
            sim.ws.tauo .= sim.ws.tau
            sim.ws.tau .= wall_stress(u, prm.bulk, g, prm.pbc, visc)
        end
        momentum_rhs!(sim.rhs, sim.dif, u, m, visc, mode, r)
        buoy = nothing
        for c in sim.comps
            b = buoyancy(c, sim)
            b === nothing || (buoy = b)
        end
        rk_stage!(u, sim.rhs, sim.rhs0, sim.dif, sim.p, f1, f2, f12, prm.body_force, m, buoy, Val(imp), r)
        sim.rhs, sim.rhs0 = sim.rhs0, sim.rhs
        imp || (sim.dif = sim.rhs)
        f = bulk_forcing(u, forced_rk, prm.bulk_velocity, g)
        if imp
            helmholtz_rhs!(u, sim.dif, f12, f, r)
            foreach((s, a) -> solve_helmholtz!(s, g, a, alpha, oned), sim.sv, u)
        else
            add_forcing!(u, forced_rk, f, g)
        end
        sim.ws === nothing || (f = wall_stress_forcing!(sim.ws, irk, (c1, c2), dt, u, prm, g))
        gradp = gradp .+ f
        boundary!(g, velocity(sim)...)
        divergence!(sim.phi, u, 1/dts, m, r)
        add_bc_rhs!(sim.phi, sim.ps, g)
        solve!(sim.ps, sim.phi)
        boundary!(g, sim.phi => g.bc_p)
        project!(u, sim.phi, dts, m, rall)
        boundary!(g, velocity(sim)...; keep_norm = true, updt_norm = (false, true))
        imp ? pressure_update_imp!(sim.p, sim.phi, m, alpha, oned, r) : pressure_update!(sim.p, sim.phi, r)
        boundary!(g, sim.p => g.bc_p; lower = false)
    end
    sim.gradp = .-gradp .* sim.dti
    foreach(c -> step_end!(c, sim), sim.comps)
    sim
end

# ## Checkpoints
#
# Three naming schemes, from `overwrite` and `keep` of `checkpoint`: a single set `fld_<name>.bin`
# overwritten at every save (`keep = 0`), `keep` rotating sets `fld_<slot>_<name>.bin`,
# or one set per save `fld_<step>_<name>.bin`. In the last two cases `fld_<name>.bin` is a symlink to
# the latest set, and the rotation is logged in `log_checkpoints.out`.
#
# All fields are first written to temporary files; only if every file is complete are they renamed
# to their final names, so an interrupted or failed save leaves the previous checkpoint usable.

function save_checkpoint!(sim)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    ow, nmax = prm.save_overwrite, prm.save_keep
    filename = if ow && nmax <= 0
        "fld"
    elseif ow
        sim.savecounter >= nmax && (sim.savecounter = 0)
        sim.savecounter += 1
        @sprintf("fld_%04d", sim.savecounter)
    else
        @sprintf("fld_%07d", sim.istep)
    end
    vars = io_vars(sim)
    saved = true
    for (name, A) in vars
        saved &= write_field(joinpath(dd, "fld_$name.tmp.bin"), A, g, sim.time, sim.istep)
    end
    !saved && ow && nmax > 0 && (sim.savecounter -= 1)
    if saved
        MPI.Barrier(g.comm)
        ismaster(g.comm) && for (name, _) in vars
            mv(joinpath(dd, "fld_$name.tmp.bin"), joinpath(dd, "$(filename)_$name.bin"); force = true)
        end
        (!ow || nmax > 0) && for (name, _) in vars
            link_latest(g.comm, dd, "$(filename)_$name.bin", "fld_$name.bin")
        end
        ow && nmax > 0 && append_row(g.comm, joinpath(dd, "log_checkpoints.out"), (sim.istep, sim.time, sim.savecounter))
        say(sim, " *** Checkpoint saved at time = ", sim.time, " time step = ", sim.istep, ". ***")
    else
        say(sim, " *** WARNING: checkpoint not saved at time = ", sim.time, " time step = ", sim.istep,
            ": files not written completely, previous checkpoint kept. ***")
    end
    MPI.Barrier(g.comm)
end

# ## The loop
#
# `advance!` runs one step, then tests the stopping criteria (`stop`: number of steps, simulated
# time, wall-clock hours since the start). Every `check_every` steps it recomputes the time step and
# the divergence, and stops the run (`kill`) if the divergence exceeds `SMALL` or is NaN; a killed run
# writes no checkpoint, to keep the last good one. Then the 0D logs (`time.out`, `forcing.out` when a
# body force or a bulk forcing is active, with the bulk velocities) every `log_every` steps or
# `log_period` of time, the outputs of the components and the events, and, unless `checkpoint =
# nothing`, a checkpoint when one is due or the run ends.

"""
    advance!(sim)

One time step with its checks, logs, outputs and checkpoints. Returns true when the run is over.
"""
function advance!(sim)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    done = false
    t12 = MPI.Wtime()
    t0 = sim.time
    say(sim, " Time step #", sim.istep + 1, " Time = ", sim.time + sim.dt)
    step!(sim)
    istep, time = sim.istep, sim.time
    istep >= prm.stop_steps && (done = true)
    time >= prm.stop_time && (done = true)
    isfinite(prm.stop_hours) && MPI.Allreduce((MPI.Wtime() - sim.wtime0)/3600, max, g.comm) >= prm.stop_hours && (done = true)
    if prm.check_every > 0 && istep % prm.check_every == 0
        say(sim, " Checking stability and divergence...")
        set_dt!(sim)
        divtot, divmax = divergence_norms(g, sim.u)
        say(sim, " Velocity divergence norms: Mean = ", divtot, " | Maximum = ", divmax)
        if (divmax > SMALL && prm.check_divergence) || isnan(divtot)
            say(sim, " ERROR: maximum divergence is too large.\n Aborting...")
            done = sim.kill = true
        end
    end
    if output_due(istep, prm.log_every, prm.log_period, t0, time)
        append_row(g.comm, joinpath(dd, "time.out"), (istep, sim.dt, time))
        if any(abs.(prm.body_force) .> 0) || any(abs.(sim.gradp) .> 0)
            mvel = ntuple(d -> abs(prm.body_force[d]) > 0 || abs(sim.gradp[d]) > 0 ?
                             bulk_mean(sim.u[d], d == 3 ? g.vol_c : g.vol_f, g) : 0.0, 3)
            append_row(g.comm, joinpath(dd, "forcing.out"), (time, prm.body_force..., sim.gradp..., mvel...))
        end
        foreach(c -> log_step!(c, sim), sim.comps)
    end
    foreach(c -> output!(c, sim, t0, time, false), sim.comps)
    if prm.saving && !sim.kill && (output_due(istep, prm.save_every, prm.save_period, t0, time) || done)
        save_checkpoint!(sim)
    end
    if prm.timing
        t12 = MPI.Wtime() - t12
        np = MPI.Comm_size(g.comm)
        say(sim, " Average, minimum & maximum elapsed time: ")
        av, mn, mx = MPI.Allreduce(t12, +, g.comm)/np, MPI.Allreduce(t12, min, g.comm), MPI.Allreduce(t12, max, g.comm)
        say(sim, " ", av, " ", mn, " ", mx)
        istep > 1 && (sim.twall += av; sim.nwall += 1)      # the first step includes compilation
    end
    sim.done = done
end

# The average wall time per step leaves out the first step, which includes the compilation.

function finish!(sim)
    sim.nwall > 0 && say(sim, @sprintf(" wall time per step (without the first): %.4e s", sim.twall/sim.nwall))
    foreach(c -> finalize!(c, sim), sim.comps)
    sim.kill || say(sim, " *** End ***")
    sim
end

# The whole run.

function run!(sim)
    start!(sim)
    say(sim, " *** Calculation loop starts now ***")
    while !advance!(sim) end
    finish!(sim)
end

# `run_case` builds and runs a `Sim` in one call. It releases the grid at the end (but not MPI, so
# that several runs can follow in one process, e.g. a run and its restart) and turns an aborted run
# into an error.

"""
    run_case(; kw...)

`Sim(; kw...)`, then `run!`. Returns the `Sim`.
"""
function run_case(; kw...)
    sim = run!(Sim(; kw...))
    finalize_global_grid(; finalize_MPI = false)
    sim.kill && error("simulation aborted")
    sim
end
