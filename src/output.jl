# field outputs (profiles, slices, 3D fields): the lists below are the defaults; add or remove entries in a case script instead of editing the source, e.g.
#   push!(out.profiles, Profile("umean_y", s -> s.u, 2, :c))

struct Profile        # plane average along idir (write_profile); z: :c or :f coordinates in z
    name::String; get::Function; idir::Int; z::Symbol; dz::Symbol
end
Profile(name, get, idir, z) = Profile(name, get, idir, z, z == :c ? :f : :c)

struct Slice          # plane inorm = islice of a field (out2d), islice computed from ng
    name::String; var::String; get::Function; inorm::Int; islice::Function; log::String
end

struct Field3d        # structured subset lo:nskip:hi of a field (out3d); hi computed from ng
    name::String; var::String; get::Function; lo::NTuple{3,Int}; hi::Function; nskip::NTuple{3,Int}; log::String
end

Base.@kwdef mutable struct Output <: Component
    profiles::Vector{Profile} = Profile[]
    slices::Vector{Slice} = Slice[]
    volumes::Vector{Field3d} = Field3d[]
    defaults::Bool = true
end

function setup!(c::Output, sim)
    c.defaults || return
    mid = ng -> max(1, ng[2] ÷ 2)
    full = ng -> ng
    append!(c.profiles, [Profile("umean_z", s -> s.u, 3, :c, :f), Profile("vmean_z", s -> s.v, 3, :c, :f),
                      Profile("wmean_z", s -> s.w, 3, :f, :c)])
    sim.prm.nscal > 0 && push!(c.profiles, Profile("scal_01_mean", s -> scalar(s, 1), 3, :c, :c))
    log2 = "log_visu_2d_slice_1.out"
    append!(c.slices, [Slice("vex_slice", "Velocity_X", s -> s.u, 2, mid, log2), Slice("vey_slice", "Velocity_Y", s -> s.v, 2, mid, log2),
                      Slice("vez_slice", "Velocity_Z", s -> s.w, 2, mid, log2), Slice("pre_slice", "Pressure_P", s -> s.p, 2, mid, log2)])
    append!(c.volumes, [Field3d("vex", "Velocity_X", s -> s.u, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("vey", "Velocity_Y", s -> s.v, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("vez", "Velocity_Z", s -> s.w, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("pre", "Pressure_P", s -> s.p, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out")])
    for i in 1:sim.prm.nscal
        t = @sprintf("%03d", i)
        push!(c.slices, Slice("sca_$(t)_slice", "Scalar_S$t", s -> scalar(s, i), 2, mid, log2))
        push!(c.volumes, Field3d("sca_$(t)", "Scalar_S$t", s -> scalar(s, i), (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"))
    end
end

function output!(c::Output, sim, t0, t1, start)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    due(i, t) = is_output_due(sim.istep, i, t, t0, t1; start, restart = prm.restart)
    num = @sprintf("%07d", sim.istep)
    if due(prm.iout1d, prm.tout1d)
        for o in c.profiles
            write_profile(joinpath(dd, "$(o.name)_fld_$num.out"), o.get(sim), g, o.idir, o.z == :c ? g.zc_g : g.zf_g,
                  o.dz == :f ? g.dzf : g.dzc)
        end
    end
    if due(prm.iout2d, prm.tout2d)
        for o in c.slices
            lo_out = ntuple(d -> d == o.inorm ? o.islice(g.ng) : 1, 3)
            hi_out = ntuple(d -> d == o.inorm ? o.islice(g.ng) : g.ng[d], 3)
            log_output(dd, "$(o.name)_fld_$num.bin", o.log, o.var, o.get(sim), g, lo_out, hi_out, (1, 1, 1), sim)
        end
    end
    if due(prm.iout3d, prm.tout3d)
        for o in c.volumes
            log_output(dd, "$(o.name)_fld_$num.bin", o.log, o.var, o.get(sim), g, o.lo, o.hi(g.ng), o.nskip, sim)
        end
    end
end

function log_output(dd, fbin, flog, var, A, g, lo_out, hi_out, nskip, sim)
    write_subset(joinpath(dd, fbin), A, g, lo_out, hi_out, nskip)
    ismaster(g.comm) || return
    open(joinpath(dd, flog), "a") do io
        println(io, fbin, " ", var, join(lpad.((lo_out..., hi_out..., nskip...), 5)), fe16(sim.time), lpad(sim.istep, 7))
    end
end

# plane average of A along idir (write_profile); z_g: global z coordinates (0:ng+1), dz: local spacing (0:n+1)
function write_profile(fname, A, g, idir, z_g, dz)
    ng, n, lo, dl, l = g.ng, g.n, g.lo, g.dl, g.l
    p1d = zeros(ng[idir])
    if idir == 3
        r = dl[1]*dl[2]/(l[1]*l[2])
        for k in 1:n[3]
            s = 0.0
            for j in 1:n[2], i in 1:n[1]
                s += A[i+1, j+1, k+1]*r
            end
            p1d[lo[3]+k-1] = s
        end
    elseif idir == 2
        r = dl[1]/(l[1]*l[3])
        for j in 1:n[2]
            s = 0.0
            for k in 1:n[3], i in 1:n[1]
                s += A[i+1, j+1, k+1]*dz[k+1]*r
            end
            p1d[lo[2]+j-1] = s
        end
    else
        r = dl[2]/(l[2]*l[3])
        for i in 1:n[1]
            s = 0.0
            for k in 1:n[3], j in 1:n[2]
                s += A[i+1, j+1, k+1]*dz[k+1]*r
            end
            p1d[lo[1]+i-1] = s
        end
    end
    MPI.Allreduce!(p1d, +, g.comm)
    ismaster(g.comm) || return
    open(fname, "w") do io
        for q in 1:ng[idir]
            x = idir == 3 ? z_g[q+1] : (q - 0.5)*dl[idir]
            println(io, fes(x), " ", fes(p1d[q]))
        end
    end
end
