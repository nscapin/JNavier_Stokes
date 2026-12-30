# Lid-driven cavity, Re = 100

A square cavity of side $L = 1$ with the upper wall ($z = 1$) sliding at $u = 1$ and the other walls
at rest. The flow is two-dimensional in the $x$-$z$ plane: $32 \times 32$ cells, a single periodic
cell in $y$. With unit lid velocity and side, $\nu = 1/100$ gives $Re = UL/\nu = 100$. The run starts
from rest with explicit diffusion and stops at $t = 30$, long enough for the steady state. The $z$
direction is split over 4 MPI tasks.

```julia
using JNavierStokes

sim = Sim(n = (32, 1, 32), L = (1, 1/32, 1), ν = 1/100,
          bc = (x = wall(), z = (wall(), wall(u = (1, 0, 0)))),
          ranks = (1, 4), stop = (t = 30.0,))
run!(sim)
```


---
Source: [`examples/cavity/cavity.jl`](../../../examples/cavity/cavity.jl)
