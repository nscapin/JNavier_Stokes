# transported scalars (&scalar of the input), with Boussinesq buoyancy of scalar 1

mutable struct Scalar
    val::Any; ds::Any; dso::Any; dsd::Any
    alpha::Float64; ini::String
    bc::BC
    source::Float64; is_forced::Bool; scalf::Float64
    f::Float64
    solver::Any
end

Base.@kwdef mutable struct Scalars <: Component
    s::Vector{Scalar} = Scalar[]
    beta::Float64 = 0.0
    is_boussinesq_buoyancy::Bool = false
    fs::Vector{Float64} = Float64[]
end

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
                  imp ? Solver(sim.pw, g.ng, g.dli, g.dzci_g, g.dzfi_g, cbc[:, :, i], bc[:, :, i], ('c', 'c', 'c')) : nothing)
           for i in 1:ns]
    c.fs = zeros(ns)
end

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

initial!(c::Scalars, sim) = foreach(s -> init_scalar!(s.val, s.ini, s.bc.value, s.alpha, s.is_forced, s.scalf, sim.g), c.s)
io_fields(c::Scalars) = [@sprintf("s_%03d", i) => s.val for (i, s) in enumerate(c.s)]
bound!(c::Scalars, sim) = foreach(s -> boundary!(sim.g, s.val => s.bc), c.s)
max_diffusivity(c::Scalars) = isempty(c.s) ? 0.0 : maximum(s.alpha for s in c.s)
step_begin!(c::Scalars, sim) = fill!(c.fs, 0.0)

function substep!(c::Scalars, sim, irk)
    g, prm = sim.g, sim.prm
    c1, c2 = RK3[irk]
    dt = sim.dt
    f1, f2 = c1*dt, c2*dt
    f12 = f1 + f2
    dtrk = (c1 + c2)*dt
    imp, oned = prm.is_impdiff, prm.is_impdiff_1d
    mode = !imp ? Val(:exp) : oned ? Val(:imp1d) : Val(:imp)
    ri = ntuple(d -> 2:g.n[d]+1, 3)
    u, v, w = sim.u, sim.v, sim.w
    for (i, s) in enumerate(c.s)
        launch!(scalar_rhs!, ri, s.ds, s.dsd, u, v, w, s.val, g.dli[1], g.dli[2], g.dzci, g.dzfi, s.alpha, mode)
        launch!(scalar_stage!, ri, s.val, s.ds, s.dso, s.dsd, f1, f2, f12, s.source, Val(imp))
        s.ds, s.dso = s.dso, s.ds
        s.is_forced && (s.f = s.scalf - bulk_mean(s.val, g.vol_f, g))
        imp && launch!(helmholtz_rhs_scalar!, ri, s.val, s.dsd, f12)
        s.is_forced && launch!(add_const!, ri, s.val, s.f)
        c.fs[i] += s.f
        imp && solve_helmholtz!(s.solver, g, s.val, -0.5*s.alpha*dtrk, oned)
        boundary!(g, s.val => s.bc)
    end
end

function buoyancy(c::Scalars, sim)
    c.is_boussinesq_buoyancy || return nothing
    (c.s[1].val, sim.prm.gacc..., c.beta)
end

step_end!(c::Scalars, sim) = (c.fs .*= sim.dti)

# forcing_s_###.out; `fs .= source` for an unforced scalar overwrites every entry (kept for output compatibility)
function log_step!(c::Scalars, sim)
    for (i, s) in enumerate(c.s)
        s.is_forced || abs(s.source) > 0 || continue
        m = bulk_mean(s.val, sim.g.vol_f, sim.g)
        s.is_forced || (c.fs .= s.source)
        append_row(sim.g.comm, joinpath(sim.datadir, @sprintf("forcing_s_%03d.out", i)), (sim.time, c.fs[i], m))
    end
end
