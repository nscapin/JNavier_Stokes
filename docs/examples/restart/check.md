# Checkpoint and restart: check

Reads the outputs of `restart.jl` (see that file for the setup).

```julia
const NP = 4
```

The final checkpoints of the two runs are compared field by field (velocity, pressure, scalar):
the largest difference must be exactly zero. The step and time stored with `u` must be equal, and
the logs `time.out` and `forcing.out`, written partly before and partly after the restart, must be
byte-for-byte identical to those of the continuous run.

```julia
function check(d)
    c = joinpath(dirname(d), "data_cont")
    r = Result[]
    for f in ("u", "v", "w", "p", "s_001")
        (a, ta, na), (b, tb, nb) = field(d, f), field(c, f)
        push!(r, compare("max|$f - continuous|", maximum(abs.(a .- b)), 0.0))
        f == "u" && append!(r, [compare("step", na, nb), compare("time", ta, tb)])
    end
    for f in ("time.out", "forcing.out")
        push!(r, compare("$f identical", read(joinpath(d, f)) == read(joinpath(c, f)), true))
    end
    r
end
```


---
Source: [`examples/restart/check.jl`](../../../examples/restart/check.jl)
