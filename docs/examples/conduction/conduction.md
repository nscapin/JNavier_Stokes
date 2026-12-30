# Steady conduction of two tracers

Two tracers diffuse in a fluid at rest between two walls at $z = 0$ and $z = 1$, periodic in $x$ and
$y$, on an $8 \times 8 \times 32$ grid. Diffusion is implicit in all directions. Both tracers start
from zero and the run stops at $t = 3$, when the transients have died out; 2 x 2 MPI tasks.

The first tracer has diffusivity 1, $s = -1/2$ at $z = 0$ and $s = 1/2$ at $z = 1$. The second has
diffusivity 2, a uniform source $q = 1$, $s = 0$ at $z = 0$ and no flux at $z = 1$. The time step is
capped at 0.005.

```julia
using JNavierStokes

sim = Sim(n = (8, 8, 32), ν = 1.0, bc = (z = wall(),), implicit = :all, dt_max = 0.005,
          tracers = [Tracer(κ = 1.0, bc = (z = (dirichlet(-0.5), dirichlet(0.5)),)),
                     Tracer(κ = 2.0, bc = (z = (dirichlet(0.0), neumann(0.0)),), source = 1.0)],
          ranks = (2, 2), stop = (t = 3.0,))
run!(sim)
```


---
Source: [`examples/conduction/conduction.jl`](../../../examples/conduction/conduction.jl)
