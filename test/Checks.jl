# helpers for examples/*/check.jl: read the files of a finished run and compare with references
module Checks

export Result, compare, regress, geometry, field, zgrid, lastrow, interp

struct Result
    name::String; value::Float64; ref::Float64; tol::Float64; ok::Bool
end

const CASE = Ref("")       # case directory, set by the runner (ref.txt lives there)
const REGEN = Ref(false)   # rewrite ref.txt instead of comparing

compare(name, v, ref; atol = 0.0, rtol = 0.0) =
    (tol = max(atol, rtol*abs(ref)); Result(name, v, ref, tol, abs(v - ref) <= tol))

# regression against ref.txt of the case ("name value" lines)
function regress(name, v; rtol = 1e-10, atol = 0.0)
    f = joinpath(CASE[], "ref.txt")
    refs = isfile(f) ? Dict(first(s) => parse(Float64, last(s)) for s in rsplit.(filter(!isempty, readlines(f)), " "; limit = 2)) :
                       Dict{String,Float64}()
    if REGEN[]
        refs[name] = v
        open(io -> foreach(k -> println(io, k, " ", repr(refs[k])), sort!(collect(keys(refs)))), f, "w")
    end
    haskey(refs, name) ? compare(name, v, refs[name]; atol, rtol) : Result(name, v, NaN, NaN, false)
end

function geometry(dir)
    l = readlines(joinpath(dir, "geometry.out"))
    Tuple(parse.(Int, split(l[1]))), Tuple(parse.(Float64, split(l[2])))
end

# checkpoint field `name` (u, v, w, p, s_001, ...): array ng1 x ng2 x ng3, time, step
function field(dir, name; file = "fld")
    ng, _ = geometry(dir)
    a = reinterpret(Float64, read(joinpath(dir, "$(file)_$name.bin")))
    n = prod(ng)
    reshape(a[1:n], ng), a[n+1], round(Int, a[n+2])
end

# z grid: dzc, dzf, zc, zf (cell centres zc, faces zf)
function zgrid(dir)
    ng, _ = geometry(dir)
    a = reinterpret(Float64, read(joinpath(dir, "grid.bin")))
    n = ng[3]
    ntuple(i -> a[(i-1)*n+1:i*n], 4)
end

lastrow(file) = parse.(Float64, split(last(filter(!isempty, strip.(readlines(file))))))

# linear interpolation of (x, y) at xi, x increasing
function interp(x, y, xi)
    i = clamp(searchsortedlast(x, xi), 1, length(x) - 1)
    y[i] + (y[i+1] - y[i])*(xi - x[i])/(x[i+1] - x[i])
end

end
