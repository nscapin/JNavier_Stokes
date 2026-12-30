# Input

The parameters are read from a namelist file: groups `&name ... /` of assignments
`key = values`, with `!` comments, logicals `T`/`F` (or `.true.`, ...), repeat counts `3*0.0`
and array sections such as `cbcvel(0:1,1:3,2) = ...`. Group and key names are case
insensitive. Every parameter has a default, so a key may be omitted. The core reads its own
keys into `Params`, and each component reads its keys from the same `Nml` object in its
`setup!`. Every read is recorded; a key nobody read is an error at the end of the setup, so a
misspelt parameter does not pass silently.
## Parsing

The body of an assignment is split into tokens at commas and blanks; a quoted string is one
token, without the quotes.

```julia
function nml_tokens(s)
    toks = String[]
    i, n = 1, lastindex(s)
    while i <= n
        c = s[i]
        if c == '\'' || c == '"'
            j = findnext(c, s, nextind(s, i))
            push!(toks, s[nextind(s, i):prevind(s, j)])
            i = nextind(s, j)
        elseif c == ',' || isspace(c)
            i = nextind(s, i)
        else
            j = i
            while j <= n && !(s[j] == ',' || isspace(s[j]))
                j = nextind(s, j)
            end
            push!(toks, s[i:prevind(s, j)])
            i = j
        end
    end
    toks
end
```

A token is a logical, an integer, a real (a `d` exponent is read as `e`) or else a string.

```julia
function nml_value(t)
    tl = lowercase(t)
    tl in ("t", ".t.", ".true.", "true") && return true
    tl in ("f", ".f.", ".false.", "false") && return false
    x = tryparse(Int, t)
    x !== nothing && return x
    x = tryparse(Float64, replace(tl, 'd' => 'e'))
    x !== nothing && return x
    t
end

function nml_values(body)
    vals = Any[]
    for t in nml_tokens(body)
        m = match(r"^(\d+)\*(.+)$", t)                      # r*c repeat
        m === nothing ? push!(vals, nml_value(t)) : append!(vals, fill(nml_value(m[2]), parse(Int, m[1])))
    end
    vals
end
```

`Nml` stores, for every group and key, the list of assignments in input order, each with its
index section (empty for the whole array) and its values. Conversion to the expected type is
left to `param`, which knows the default and hence the type. A group ends at a `/` that starts
a line; the values of a key run up to the next `key =` or `key(section) =`.

```julia
const Assign = Vector{Tuple{String,Vector{Any}}}            # (index section, values), in input order

struct Nml
    groups::Dict{String,Dict{String,Assign}}
    used::Set{Tuple{String,String}}
    file::String
end

function Nml(src)   # file name or IO
    name = src isa AbstractString ? src : "<io>"
    txt = join((first(split(l, '!')) for l in eachline(src)), '\n')   # no '!' inside strings
    groups = Dict{String,Dict{String,Assign}}()
    for m in eachmatch(r"&(\w+)(.*?)\n\s*/"s, txt * "\n")
        g = get!(groups, lowercase(m[1]), Dict{String,Assign}())
        body = m[2]
        keys = collect(eachmatch(r"([A-Za-z_]\w*)\s*(\([^)]*\))?\s*=", body))
        for (q, k) in enumerate(keys)
            last = q < length(keys) ? keys[q+1].offset - 1 : lastindex(body)
            sec = k[2] === nothing ? "" : k[2][2:end-1]
            push!(get!(g, lowercase(k[1]), Assign()), (sec, nml_values(body[k.offset+length(k.match):last])))
        end
    end
    Nml(groups, Set{Tuple{String,String}}(), name)
end

# `assignments` marks the key as used, also when it is absent
hasgroup(nml, grp) = haskey(nml.groups, grp)
assignments(nml, grp, key) = (push!(nml.used, (grp, key)); get(get(nml.groups, grp, Dict{String,Assign}()), key, Assign()))
```

Conversion of a parsed value to the type of the default; integers are accepted for reals and
any value for strings, everything else is an error naming the key.

```julia
conv(::Type{Bool}, x::Bool, key) = x
conv(::Type{Int}, x::Integer, key) = Int(x)
conv(::Type{Float64}, x::Real, key) = Float64(x)
conv(::Type{String}, x, key) = string(x)
conv(::Type{Char}, x, key) = (s = string(x); length(s) == 1 ? s[1] : error("`$key`: expected one character, got '$s'"))
conv(T, x, key) = error("`$key`: cannot read '$x' as $T")
```

## Reading parameters

`param(nml, group, key, default)` returns the value of `key`, with the type of `default`. For a
scalar the last assignment wins and must hold a single value.

```julia
function param(nml, grp, key, default::T) where T
    a = assignments(nml, grp, key)
    isempty(a) && return default
    vals = last(a)[2]
    length(vals) == 1 || error("`$grp/$key`: expected one value")
    conv(T, vals[1], key)
end
```

For an array the assignments are applied in order on top of the default. `lb` gives the lower
bounds of the indices as written in the input, e.g. `cbcvel(0:1,1:3,1:3)` has
`lb = (0, 1, 1)`. A section index may be a single value, `a:b`, `a:`, `:b` or `:`; the values
fill the selected elements in column-major order, and fewer values than elements leave the rest
unchanged. Tuples are read as vectors.

```julia
function param(nml, grp, key, default::AbstractArray{T}, lb = ntuple(_ -> 1, ndims(default))) where T
    A = copy(default)
    for (sec, vals) in assignments(nml, grp, key)
        full = ntuple(d -> lb[d]:lb[d]+size(A, d)-1, ndims(A))
        r = full
        if !isempty(sec)
            parts = split(sec, ',')
            length(parts) == ndims(A) || error("`$grp/$key($sec)`: wrong number of indices")
            r = ntuple(ndims(A)) do d
                s = strip(parts[d])
                occursin(':', s) || return parse(Int, s):parse(Int, s)
                a, b = strip.(split(s, ':'))
                (isempty(a) ? full[d][1] : parse(Int, a)):(isempty(b) ? full[d][end] : parse(Int, b))
            end
        end
        idx = CartesianIndices(ntuple(d -> r[d] .- (lb[d] - 1), ndims(A)))
        length(vals) <= length(idx) || error("`$grp/$key`: too many values")
        for (q, v) in enumerate(vals)
            A[idx[q]] = conv(T, v, key)
        end
    end
    A
end

param(nml, grp, key, default::NTuple{N,T}) where {N,T} = Tuple(param(nml, grp, key, collect(default)))
```

## Unused keys

Called once all the components have read their input. Groups listed in `IGNORED_GROUPS` may
appear in an input file but are not read.

```julia
const IGNORED_GROUPS = ("cudecomp",)

function check_unused(nml)
    bad = String[]
    for (grp, keys) in nml.groups, k in keys
        grp in IGNORED_GROUPS || (grp, first(k)) in nml.used || push!(bad, "&$grp $(first(k))")
    end
    isempty(bad) || error("unknown input parameter(s) in $(nml.file): " * join(sort(bad), ", "))
    nothing
end
```

## Core parameters

The parameters of the flow solver, from the groups `&dns`, `&numerics`, `&other_options` and
`&io`; the defaults are in the constructor below. Boundary conditions are stored with the side
index $0:1$ shifted to $1:2$: `cbcvel[side, direction, component]` is the type (`P`, `D`, `N`)
and `bcvel` the value. The input gives the inverse viscosity `visci`. `is_impdiff_1d` implies
`is_impdiff`. The I/O options other than the MPI-IO backend are accepted with a warning and
ignored.

```julia
Base.@kwdef struct Params
    ng::NTuple{3,Int}; l::NTuple{3,Float64}
    gtype::Int; gr::Float64
    cfl::Float64; dtmax::Float64; dt_f::Float64
    visc::Float64
    inivel::String; is_wallturb::Bool
    nstep::Int; time_max::Float64; tw_max::Float64; stop_type::NTuple{3,Bool}
    restart::Bool; is_overwrite_save::Bool; nsaves_max::Int
    icheck::Int; iout0d::Int; iout1d::Int; iout2d::Int; iout3d::Int; isave::Int
    tout0d::Float64; tout1d::Float64; tout2d::Float64; tout3d::Float64; tsave::Float64
    cbcvel::Array{Char,3}; cbcpre::Matrix{Char}            # (0:1 -> 1:2, dir, comp)
    bcvel::Array{Float64,3}; bcpre::Matrix{Float64}
    bforce::NTuple{3,Float64}; is_forced::NTuple{3,Bool}; velf::NTuple{3,Float64}
    is_bulk_forcing_wall_shear::Bool
    gacc::NTuple{3,Float64}; nscal::Int
    dims::NTuple{2,Int}; ipencil_axis::Int
    is_impdiff::Bool; is_impdiff_1d::Bool; is_poisson_dtdma::Bool; is_gridpoint_natural_channel::Bool
    is_debug::Bool; is_debug_poisson::Bool; is_timing::Bool; is_mask_divergence_check::Bool
end

function Params(nml::Nml)
    d(k, v, lb...) = param(nml, "dns", k, v, lb...)
    o(g, k, v) = param(nml, g, k, v)
    P = 'P'
    imp1d = o("numerics", "is_impdiff_1d", false)
    ipa = d("ipencil_axis", 1)
    if ipa ∉ 1:3
        @warn "ipencil_axis = $ipa is not 1/2/3, using 1"
        ipa = 1
    end
    io = o("io", "io_backend", "mpiio")
    io == "mpiio" || @warn "io_backend = $io not available, using mpiio"
    o("io", "is_use_compression", false) && @warn "is_use_compression ignored with mpiio"
    Params(; ng = d("ng", (64, 64, 64)), l = d("l", (3.0, 1.5, 1.0)), gtype = d("gtype", 1), gr = d("gr", 0.0),
           cfl = d("cfl", 0.95), dtmax = d("dtmax", 1e9), dt_f = d("dt_f", -1.0), visc = d("visci", 1000.0)^(-1),
           inivel = d("inivel", "zer"), is_wallturb = d("is_wallturb", false),
           nstep = d("nstep", 1000), time_max = d("time_max", 100.0), tw_max = d("tw_max", 0.1),
           stop_type = d("stop_type", (true, false, false)),
           restart = d("restart", false), is_overwrite_save = d("is_overwrite_save", true), nsaves_max = d("nsaves_max", 0),
           icheck = d("icheck", 10), iout0d = d("iout0d", 10), iout1d = d("iout1d", 100), iout2d = d("iout2d", 500),
           iout3d = d("iout3d", 10000), isave = d("isave", 5000),
           tout0d = d("tout0d", 0.0), tout1d = d("tout1d", 0.0), tout2d = d("tout2d", 0.0), tout3d = d("tout3d", 0.0),
           tsave = d("tsave", 0.0),
           cbcvel = d("cbcvel", fill(P, 2, 3, 3), (0, 1, 1)), cbcpre = d("cbcpre", fill(P, 2, 3), (0, 1)),
           bcvel = d("bcvel", zeros(2, 3, 3), (0, 1, 1)), bcpre = d("bcpre", zeros(2, 3), (0, 1)),
           bforce = d("bforce", (0.0, 0.0, 0.0)), is_forced = d("is_forced", (false, false, false)),
           velf = d("velf", (0.0, 0.0, 0.0)), is_bulk_forcing_wall_shear = d("is_bulk_forcing_wall_shear", false),
           gacc = d("gacc", (0.0, 0.0, 0.0)), nscal = max(d("nscal", 0), 0),
           dims = d("dims", (0, 0)), ipencil_axis = ipa,
           is_impdiff = o("numerics", "is_impdiff", false) || imp1d, is_impdiff_1d = imp1d,
           is_poisson_dtdma = o("numerics", "is_poisson_dtdma", false),
           is_gridpoint_natural_channel = o("numerics", "is_gridpoint_natural_channel", false),
           is_debug = o("other_options", "is_debug", true), is_debug_poisson = o("other_options", "is_debug_poisson", false),
           is_timing = o("other_options", "is_timing", true),
           is_mask_divergence_check = o("other_options", "is_mask_divergence_check", false))
end
```


---
Source: [`src/input.jl`](../../src/input.jl)
