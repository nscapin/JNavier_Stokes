# the simulation: core state + components, and the time loop

const RK3 = ((32/60, 0.0), (25/60, -17/60), (45/60, -25/60))
const SMALL = eps()*10.0^7                       # epsilon*10^(precision/2)

mutable struct Sim
    prm::Params; nml::Nml
    g::Grid; pw::PencilWork; ps::Solver; sv::Any
    u::Any; v::Any; w::Any; p::Any; pp::Any
    du::Any; dv::Any; dw::Any; duo::Any; dvo::Any; dwo::Any; dud::Any; dvd::Any; dwd::Any
    comps::Vector{Component}
    ws::Union{Nothing,WallStress}
    istep::Int; time::Float64; dt::Float64; dti::Float64; dt_cfl::Float64
    dlmin::Float64; alpha_max::Float64
    dpdl::NTuple{3,Float64}
    datadir::String; savecounter::Int; twi::Float64; kill::Bool
end

velocity(sim) = (sim.u => sim.g.bc_vel[1], sim.v => sim.g.bc_vel[2], sim.w => sim.g.bc_vel[3])
scalar(sim, i) = first(c for c in sim.comps if c isa Scalars).s[i].val
say(sim, x...) = ismaster(sim.g.comm) && println(x...)

"""
    Sim(input; components = Component[], output = Output(), datadir = "data")

Reads the namelist `input` (file name or IO), sets up grid, solvers and fields. Scalars are added
when `nscal > 0`; `components` are user extensions, `output` the field outputs (`nothing`: none).
"""
function Sim(input; components = Component[], output = Output(), datadir = "data")
    MPI.Initialized() || MPI.Init()
    twi = MPI.Wtime()
    nml = Nml(input)
    prm = Params(nml)
    prm.is_poisson_dtdma && error("is_poisson_dtdma = T is not available")
    g = Grid(prm)
    prm.is_impdiff && any(g.n[d] == 1 && g.ng[d] > 1 for d in 1:3) &&
        error("implicit diffusion needs at least 2 points per task along decomposed directions")
    pw = PencilWork(g.topo, g.ng, g.ipencil)
    range_local(pencil((pw.px, pw.py, pw.pz)[g.ipencil])) == ntuple(d -> g.lo[d]:g.hi[d], 3) ||
        error("pencil/halo layout mismatch")
    ps = Solver(pw, g.ng, g.dli, g.dzci_g, g.dzfi_g, prm.cbcpre, prm.bcpre, ('c', 'c', 'c'); singular = all(prm.cbcpre .!= 'D'))
    cfs = (('f', 'c', 'c'), ('c', 'f', 'c'), ('c', 'c', 'f'))
    sv = prm.is_impdiff ? ntuple(c -> Solver(pw, g.ng, g.dli, g.dzci_g, g.dzfi_g, prm.cbcvel[:, :, c], prm.bcvel[:, :, c], cfs[c]), 3) :
                          nothing
    sz = g.n .+ 2
    z() = @zeros(sz...)
    u, v, w, p, pp, du, dv, dw, duo, dvo, dwo = (z() for _ in 1:11)
    dud, dvd, dwd = prm.is_impdiff ? (z(), z(), z()) : (du, dv, dw)
    comps = Component[]
    if prm.nscal > 0
        push!(comps, Scalars())
    else
        foreach(k -> push!(nml.used, ("scalar", k)), keys(get(nml.groups, "scalar", Dict())))   # read only if nscal > 0
    end
    append!(comps, components)
    output === nothing || push!(comps, output)
    sim = Sim(prm, nml, g, pw, ps, sv, u, v, w, p, pp, du, dv, dw, duo, dvo, dwo, dud, dvd, dwd, comps,
              prm.is_bulk_forcing_wall_shear ? WallStress() : nothing,
              0, 0.0, 0.0, 0.0, 0.0, min_spacing(g, prm.is_impdiff_1d), 0.0, (0.0, 0.0, 0.0), datadir, 0, twi, false)
    foreach(c -> setup!(c, sim), comps)
    check_unused(nml)
    err = vcat(check_input(prm, g), (check(c, sim) for c in comps)...)
    isempty(err) || error(join(("ERROR: " * e for e in unique(err)), "\n"))
    sim.alpha_max = maximum((max_diffusivity(c) for c in comps); init = 0.0)
    sim
end

io_vars(sim) = vcat(["u" => sim.u, "v" => sim.v, "w" => sim.w, "p" => sim.p], (io_fields(c) for c in sim.comps)...)

function set_dt!(sim)
    prm = sim.prm
    sim.dt_cfl = dt_max(sim.g, prm.visc, sim.alpha_max, sim.dlmin, sim.u, sim.v, sim.w;
                       imp3d = prm.is_impdiff && !prm.is_impdiff_1d)
    sim.dt = prm.dt_f > 0 ? prm.dt_f : min(prm.cfl*sim.dt_cfl, prm.dtmax)
    sim.dti = 1/sim.dt
    say(sim, " dt_cfl = ", sim.dt_cfl, " dt = ", sim.dt)
end

# initial condition or checkpoint, boundary conditions, startup outputs, first time step
function start!(sim)
    prm, g = sim.prm, sim.g
    if prm.is_debug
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
        init_velocity!(sim.u, sim.v, sim.w, sim.p, prm, g)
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
        if prm.is_overwrite_save && prm.nsaves_max > 0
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

function step!(sim)
    prm, g = sim.prm, sim.g
    n = g.n
    ri = ntuple(d -> 2:n[d]+1, 3); ra = ntuple(d -> 1:n[d]+2, 3)
    dxi, dyi = g.dli[1], g.dli[2]
    imp, oned = prm.is_impdiff, prm.is_impdiff_1d
    mode = !imp ? Val(:exp) : oned ? Val(:imp1d) : Val(:imp)
    forced_rk = prm.is_forced .& !prm.is_bulk_forcing_wall_shear
    visc, dt = prm.visc, sim.dt
    sim.istep += 1
    sim.time += dt
    dpdl = (0.0, 0.0, 0.0)
    foreach(c -> step_begin!(c, sim), sim.comps)
    for (irk, (c1, c2)) in enumerate(RK3)
        f1, f2 = c1*dt, c2*dt
        f12 = f1 + f2
        dtrk = (c1 + c2)*dt
        dtrki = 1/dtrk
        alpha = -0.5*visc*dtrk
        foreach(c -> substep!(c, sim, irk), sim.comps)
        if sim.ws !== nothing
            sim.ws.tauo .= sim.ws.tau
            sim.ws.tau .= wall_stress(sim.u, sim.v, sim.w, prm.is_forced, g, prm.cbcpre, visc)
        end
        u, v, w = sim.u, sim.v, sim.w
        launch!(momentum_rhs!, ri, sim.du, sim.dv, sim.dw, sim.dud, sim.dvd, sim.dwd, u, v, w,
                dxi, dyi, g.dzci, g.dzfi, g.rdzm, g.rdzp, visc, mode)
        buoy = nothing
        for c in sim.comps
            b = buoyancy(c, sim)
            b === nothing || (buoy = b)
        end
        launch!(rk_stage!, ri, u, v, w, sim.du, sim.dv, sim.dw, sim.duo, sim.dvo, sim.dwo, sim.dud, sim.dvd, sim.dwd,
                sim.p, f1, f2, f12, prm.bforce..., dxi, dyi, g.dzci, buoy, Val(imp))
        sim.du, sim.duo = sim.duo, sim.du; sim.dv, sim.dvo = sim.dvo, sim.dv; sim.dw, sim.dwo = sim.dwo, sim.dw
        imp || (sim.dud = sim.du; sim.dvd = sim.dv; sim.dwd = sim.dw)
        f = bulk_forcing(u, v, w, forced_rk, prm.velf, g)
        if imp
            launch!(helmholtz_rhs!, ri, u, v, w, sim.dud, sim.dvd, sim.dwd, f12, f...)
            for (s, a) in zip(sim.sv, (u, v, w))
                solve_helmholtz!(s, g, a, alpha, oned)
            end
        else
            add_forcing!(u, v, w, forced_rk, f, g)
        end
        sim.ws === nothing || (f = wall_stress_forcing!(sim.ws, irk, (c1, c2), dt, u, v, w, prm, g))
        dpdl = dpdl .+ f
        boundary!(g, velocity(sim)...)
        launch!(divergence!, ri, sim.pp, u, v, w, dtrki, dtrki*dxi, dtrki*dyi, g.dzfi)
        add_bc_rhs!(sim.pp, sim.ps, g)
        solve!(sim.ps, sim.pp)
        boundary!(g, sim.pp => g.bc_p)
        launch!(project!, ra, u, v, w, sim.pp, dtrk*dxi, dtrk*dyi, dtrk, g.dzci)
        boundary!(g, velocity(sim)...; keep_norm = true, updt_norm = (false, true))
        if imp
            launch!(pressure_update_imp!, ri, sim.p, sim.pp, dxi, dyi, g.dzci, g.dzfi, alpha, oned)
        else
            launch!(pressure_update!, ri, sim.p, sim.pp)
        end
        boundary!(g, sim.p => g.bc_p; lower = false)
    end
    sim.dpdl = .-dpdl .* sim.dti
    foreach(c -> step_end!(c, sim), sim.comps)
    sim
end

function save_checkpoint!(sim)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    ow, nmax = prm.is_overwrite_save, prm.nsaves_max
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

function run!(sim)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    start!(sim)
    say(sim, " *** Calculation loop starts now ***")
    done = false
    tstep = 0.0; nt = 0
    while !done
        t12 = MPI.Wtime()
        t0 = sim.time
        say(sim, " Time step #", sim.istep + 1, " Time = ", sim.time + sim.dt)
        step!(sim)
        istep, time = sim.istep, sim.time
        prm.stop_type[1] && istep >= prm.nstep && (done = true)
        prm.stop_type[2] && time >= prm.time_max && (done = true)
        prm.stop_type[3] && MPI.Allreduce((MPI.Wtime() - sim.twi)/3600, max, g.comm) >= prm.tw_max && (done = true)
        if prm.icheck > 0 && istep % prm.icheck == 0
            say(sim, " Checking stability and divergence...")
            set_dt!(sim)
            divtot, divmax = divergence_norms(g, sim.u, sim.v, sim.w)
            say(sim, " Velocity divergence norms: Mean = ", divtot, " | Maximum = ", divmax)
            if (divmax > SMALL && !prm.is_mask_divergence_check) || isnan(divtot)
                say(sim, " ERROR: maximum divergence is too large.\n Aborting...")
                done = sim.kill = true
            end
        end
        if is_output_due(istep, prm.iout0d, prm.tout0d, t0, time)
            append_row(g.comm, joinpath(dd, "time.out"), (istep, sim.dt, time))
            if any(abs.(prm.bforce) .> 0) || any(abs.(sim.dpdl) .> 0)
                mvel = ntuple(d -> abs(prm.bforce[d]) > 0 || abs(sim.dpdl[d]) > 0 ?
                                 bulk_mean((sim.u, sim.v, sim.w)[d], d == 3 ? g.vol_c : g.vol_f, g) : 0.0, 3)
                append_row(g.comm, joinpath(dd, "forcing.out"), (time, prm.bforce..., sim.dpdl..., mvel...))
            end
            foreach(c -> log_step!(c, sim), sim.comps)
        end
        foreach(c -> output!(c, sim, t0, time, false), sim.comps)
        if (prm.isave > 0 || prm.tsave > 0) && !sim.kill && (is_output_due(istep, prm.isave, prm.tsave, t0, time) || done)
            save_checkpoint!(sim)
        end
        if prm.is_timing
            t12 = MPI.Wtime() - t12
            np = MPI.Comm_size(g.comm)
            say(sim, " Average, minimum & maximum elapsed time: ")
            av, mn, mx = MPI.Allreduce(t12, +, g.comm)/np, MPI.Allreduce(t12, min, g.comm), MPI.Allreduce(t12, max, g.comm)
            say(sim, " ", av, " ", mn, " ", mx)
            istep > 1 && (tstep += av; nt += 1)      # the first step includes compilation
        end
    end
    nt > 0 && say(sim, @sprintf(" wall time per step (without the first): %.4e s", tstep/nt))
    foreach(c -> finalize!(c, sim), sim.comps)
    sim.kill || say(sim, " *** End ***")
    sim
end

"""
    run_case(input = "input.nml"; kw...)

Runs a case: `Sim(input; kw...)`, then `run!`. Returns the `Sim`.
"""
function run_case(input = "input.nml"; kw...)
    sim = run!(Sim(input; kw...))
    finalize_global_grid(; finalize_MPI = false)
    sim.kill && error("simulation aborted")
    sim
end
