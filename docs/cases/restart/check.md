# Checkpoint and restart

A run interrupted and restarted from its checkpoint must give the same result, to the last bit, as
the same run done in one go. The case combines several features whose state the checkpoint must carry: a
channel of size $3 \times 1.5 \times 1$ on $16^3$ cells, walls at $z = 0$ and $z = 1$, bulk velocity
held at 1 by the forcing, `visci = 2000`, started from a Poiseuille profile with a perturbation
(`is_wallturb = T`); a scalar with $s = 0$ at the lower wall and $s = 1$ at the upper wall, coupled
to the flow by Boussinesq buoyancy ($\beta = 0.5$, gravity along $-z$); implicit diffusion in all
directions; 2 x 2 MPI tasks.

`run.jl` makes the two runs: 40 steps in `data_cont/`, then 20 steps and a restart to step 40 in
`data/`. The split falls on a multiple of `icheck = 10`, where the continuous run recomputes the
time step; the restart recomputes it from the same fields, so both runs use the same $\Delta t$.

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
Source: [`cases/restart/check.jl`](../../../cases/restart/check.jl)
