# Laminar flow in a square duct

Fully developed laminar flow along $x$ in a duct of square section, side $h = 1$, walls at $y = 0, 1$
and $z = 0, 1$, periodic in $x$; $\nu = 1$, grid $4 \times 32 \times 32$. The bulk velocity is held
at $U = 1$ by the bulk forcing, which adjusts a uniform pressure gradient at every step. The run
starts from rest and stops at $t = 1$, with explicit diffusion; 2 x 2 MPI tasks.

```julia
using JNavierStokes

sim = Sim(n = (4, 32, 32), ν = 1.0, bc = (y = wall(), z = wall()), bulk_velocity = (x = 1.0,),
          ranks = (2, 2), stop = (t = 1.0,))
run!(sim)
```


---
Source: [`examples/duct/duct.jl`](../../../examples/duct/duct.jl)
