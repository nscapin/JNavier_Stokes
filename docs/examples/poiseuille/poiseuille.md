# Plane Poiseuille flow

Laminar flow along $x$ between two walls at $z = 0$ and $z = h = 1$, periodic in $x$ and $y$,
$\nu = 1$, on an $8 \times 8 \times 32$ grid. The bulk velocity is held at $U = 1$ by the bulk
forcing, which adjusts a uniform pressure gradient at every step. The run starts from rest, uses
explicit diffusion and stops at $t = 2$, two viscous times $h^2/\nu$; 2 x 2 MPI tasks.

```julia
using JNavierStokes

sim = Sim(n = (8, 8, 32), ν = 1.0, bc = (z = wall(),), bulk_velocity = (x = 1.0,),
          ranks = (2, 2), stop = (t = 2.0,))
run!(sim)
```


---
Source: [`examples/poiseuille/poiseuille.jl`](../../../examples/poiseuille/poiseuille.jl)
