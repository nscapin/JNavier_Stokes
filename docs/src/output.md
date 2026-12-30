# Field outputs

Three kinds of output, each written when its own interval in steps (`profiles_every`,
`slices_every`, `fields_every`) or period in time (`profiles_period`, ...) is due; zero means never:

- profiles: plane averages along one direction, text files `<name>_fld_<step>.out` with two columns
  (coordinate, average);
- slices: one plane of a field, raw binary `<name>_fld_<step>.bin`;
- 3D fields: a structured subset `lo:nskip:hi` of a field (the whole field by default), raw binary.

Every binary file gets a line in a log file (file name, variable name, `lo`, `hi`, `nskip`, time,
step) so that a post-processing script can find and read it. The lists of an `Output` start with the
defaults below; a case script adds or removes entries instead of editing the source, e.g.

    push!(out.profiles, Profile("umean_y", s -> s.u.x, 2, :c))
## Output descriptions

`get` returns the array to write, given the `Sim`. A `Profile` averages over the planes normal to
`idir`; `z` says whether the $z$ coordinates written are those of the cell centres (`:c`) or faces
(`:f`), `dz` which spacing weights the average. A `Slice` is the plane `inorm = islice(ng)`, a
`Field3d` the subset `lo:nskip:hi(ng)`; both take the global grid size so that the same entry works
for any resolution.

```julia
struct Profile        # plane average along idir; z: :c or :f coordinates in z
    name::String; get::Function; idir::Int; z::Symbol; dz::Symbol
end
Profile(name, get, idir, z) = Profile(name, get, idir, z, z == :c ? :f : :c)

struct Slice          # plane inorm = islice of a field (out2d), islice computed from ng
    name::String; var::String; get::Function; inorm::Int; islice::Function; log::String
end

struct Field3d        # structured subset lo:nskip:hi of a field (out3d); hi computed from ng
    name::String; var::String; get::Function; lo::NTuple{3,Int}; hi::Function; nskip::NTuple{3,Int}; log::String
end
```

The output component, e.g. `Output(profiles_every = 100, fields_period = 0.5)`. With
`defaults = false` the lists start empty and only the entries added by the case are written.

```julia
Base.@kwdef mutable struct Output <: Component
    profiles::Vector{Profile} = Profile[]
    slices::Vector{Slice} = Slice[]
    volumes::Vector{Field3d} = Field3d[]
    defaults::Bool = true
    profiles_every::Int = 0; profiles_period::Float64 = 0.0
    slices_every::Int = 0; slices_period::Float64 = 0.0
    fields_every::Int = 0; fields_period::Float64 = 0.0
end
```

## Defaults

Profiles along $z$ of the three velocity components (and of scalar 1 if there are scalars), slices
at mid-$y$ and full 3D fields of velocity, pressure and every scalar.

```julia
function setup!(c::Output, sim)
    c.defaults || return
    mid = ng -> max(1, ng[2] ÷ 2)
    full = ng -> ng
    append!(c.profiles, [Profile("umean_z", s -> s.u.x, 3, :c, :f), Profile("vmean_z", s -> s.u.y, 3, :c, :f),
                      Profile("wmean_z", s -> s.u.z, 3, :f, :c)])
    sim.prm.nscal > 0 && push!(c.profiles, Profile("scal_01_mean", s -> scalar(s, 1), 3, :c, :c))
    log2 = "log_visu_2d_slice_1.out"
    append!(c.slices, [Slice("vex_slice", "Velocity_X", s -> s.u.x, 2, mid, log2), Slice("vey_slice", "Velocity_Y", s -> s.u.y, 2, mid, log2),
                      Slice("vez_slice", "Velocity_Z", s -> s.u.z, 2, mid, log2), Slice("pre_slice", "Pressure_P", s -> s.p, 2, mid, log2)])
    append!(c.volumes, [Field3d("vex", "Velocity_X", s -> s.u.x, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("vey", "Velocity_Y", s -> s.u.y, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("vez", "Velocity_Z", s -> s.u.z, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"),
                      Field3d("pre", "Pressure_P", s -> s.p, (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out")])
    for i in 1:sim.prm.nscal
        t = @sprintf("%03d", i)
        push!(c.slices, Slice("sca_$(t)_slice", "Scalar_S$t", s -> scalar(s, i), 2, mid, log2))
        push!(c.volumes, Field3d("sca_$(t)", "Scalar_S$t", s -> scalar(s, i), (1, 1, 1), full, (1, 1, 1), "log_visu_3d.out"))
    end
end
```

## Writing

Called at startup and after every step; `output_due` (in `io.jl`) decides from the step and from the
time interval $[t_0, t_1]$ of the last step whether each kind of output is due. File names carry the
step number on seven digits.

```julia
function output!(c::Output, sim, t0, t1, start)
    prm, g, dd = sim.prm, sim.g, sim.datadir
    due(i, t) = output_due(sim.istep, i, t, t0, t1; start, restart = prm.restart)
    num = @sprintf("%07d", sim.istep)
    if due(c.profiles_every, c.profiles_period)
        for o in c.profiles
            write_profile(joinpath(dd, "$(o.name)_fld_$num.out"), o.get(sim), g, o.idir, o.z == :c ? g.zc_glob : g.zf_glob,
                  o.dz == :f ? g.dzf : g.dzc)
        end
    end
    if due(c.slices_every, c.slices_period)
        for o in c.slices
            lo_out = ntuple(d -> d == o.inorm ? o.islice(g.ng) : 1, 3)
            hi_out = ntuple(d -> d == o.inorm ? o.islice(g.ng) : g.ng[d], 3)
            log_output(dd, "$(o.name)_fld_$num.bin", o.log, o.var, o.get(sim), g, lo_out, hi_out, (1, 1, 1), sim)
        end
    end
    if due(c.fields_every, c.fields_period)
        for o in c.volumes
            log_output(dd, "$(o.name)_fld_$num.bin", o.log, o.var, o.get(sim), g, o.lo, o.hi(g.ng), o.nskip, sim)
        end
    end
end
```

A binary subset and its line in the log file (written by the master task only).

```julia
function log_output(dd, fbin, flog, var, A, g, lo_out, hi_out, nskip, sim)
    write_subset(joinpath(dd, fbin), A, g, lo_out, hi_out, nskip)
    ismaster(g.comm) || return
    open(joinpath(dd, flog), "a") do io
        println(io, fbin, " ", var, join(lpad.((lo_out..., hi_out..., nskip...), 5)), fe16(sim.time), lpad(sim.istep, 7))
    end
end
```

A profile is the average of $A$ over the planes normal to `idir`. Along $z$ the planes are averaged
with the uniform weight $\Delta x\,\Delta y/(L_x L_y)$; along $x$ or $y$ the weight includes the local
$\Delta z$, since the grid may be stretched in $z$. Each task sums its own part of every plane, in a
fixed order (the serial reduction of `@foreach`), and an `Allreduce` adds the parts.
`z_g` are the global $z$ coordinates (indices `0:ng+1`), `dz` the local spacing (indices `0:n+1`).

```julia
function write_profile(fname, A, g, idir, z_g, dz)
    ng, n, lo, dl, l = g.ng, g.n, g.lo, g.dl, g.l
    p1d = zeros(ng[idir])
    w = idir == 3 ? dl[1]*dl[2]/(l[1]*l[2]) : dl[3 - idir]/(l[3 - idir]*l[3])
    for q in 1:n[idir]
        r = ntuple(d -> d == idir ? (q+1:q+1) : (2:n[d]+1), 3)
        s = 0.0
        @foreach reduction(+:s) r s += idir == 3 ? A[I]*w : A[I]*dz[k]*w
        p1d[lo[idir]+q-1] = s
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
```


---
Source: [`src/output.jl`](../../src/output.jl)
