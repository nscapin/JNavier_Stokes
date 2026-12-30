# Plane Couette flow

Flow between a wall at rest at $z = 0$ and a wall moving at $u = 1$ at $z = 1$, periodic in $x$ and
$y$, $\nu = 1$, on a $4 \times 4 \times 32$ grid. The fluid starts from rest; diffusion is implicit
in $z$ only, and the run stops at $t = 4$, by which time the start-up transient (time scale
$L^2/\nu = 1$) has decayed. The time step is capped at 0.005; 2 x 2 MPI tasks.

```julia
using JNavierStokes

sim = Sim(n = (4, 4, 32), ν = 1.0, bc = (z = (wall(), wall(u = (1, 0, 0))),),
          implicit = :z, dt_max = 0.005, ranks = (2, 2), stop = (t = 4.0,))
run!(sim)
```


---
Source: [`examples/couette/couette.jl`](../../../examples/couette/couette.jl)
