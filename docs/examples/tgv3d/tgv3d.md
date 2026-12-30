# Three-dimensional Taylor-Green vortex, Re = 1600

The periodic box $[0, 2\pi]^3$ on $32^3$ cells, started from

$$ u = \sin x \cos y \cos z, \qquad v = -\cos x \sin y \cos z, \qquad w = 0 , $$

with $\nu = 1/1600$, explicit diffusion, 2 x 2 MPI tasks, up to $t = 5$. At this resolution the flow
is far from resolved, and there is no exact solution to compare with. The case is a regression test:
it guards the whole time step (advection, projection, decomposition) against unintended changes.

```julia
using JNavierStokes

sim = Sim(n = (32, 32, 32), L = (2π, 2π, 2π), ν = 1/1600, init = :taylor_green,
          ranks = (2, 2), stop = (t = 5.0,))
run!(sim)
```


---
Source: [`examples/tgv3d/tgv3d.jl`](../../../examples/tgv3d/tgv3d.jl)
