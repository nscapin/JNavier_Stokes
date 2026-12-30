# Checkpoint and restart

A run interrupted and restarted from its checkpoint must give the same result, to the last bit, as
the same run done in one go. The case combines several features whose state the checkpoint must
carry: a channel of size $3 \times 1.5 \times 1$ on $16^3$ cells, walls at $z = 0$ and $z = 1$, bulk
velocity held at 1 by the forcing, $\nu = 1/2000$, started from a Poiseuille profile with a
perturbation; a tracer with $s = 0$ at the lower wall and $s = 1$ at the upper wall, coupled to the
flow by Boussinesq buoyancy ($\beta = 0.5$, gravity along $-z$); implicit diffusion in all
directions; 2 x 2 MPI tasks.

Three runs in one process: 40 steps in `data_cont/`, then 20 steps and a restart to step 40 in
`data/`. The split falls on a multiple of `check_every = 10`, where the continuous run recomputes
the time step; the restart recomputes it from the same fields, so both runs use the same
$\Delta t$. `run_case` releases the grid after each run, but not MPI.

```julia
using JNavierStokes

channel(; kw...) = run_case(; n = (16, 16, 16), L = (3, 1.5, 1), ν = 1/2000,
                            init = :poiseuille, perturb = true, bc = (z = wall(),), bulk_velocity = (x = 1.0,),
                            gravity = (0, 0, -1), boussinesq = 0.5,
                            tracers = [Tracer(κ = 1/1000, init = :linear, bc = (z = (dirichlet(0.0), dirichlet(1.0)),))],
                            implicit = :all, ranks = (2, 2), kw...)

foreach(mkpath, ("data", "data_cont"))
channel(stop = (steps = 40,), datadir = "data_cont")
channel(stop = (steps = 20,))
channel(stop = (steps = 40,), restart = true)
```


---
Source: [`examples/restart/restart.jl`](../../../examples/restart/restart.jl)
