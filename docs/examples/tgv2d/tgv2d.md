# Two-dimensional Taylor-Green vortex, explicit diffusion

A periodic array of vortices in the box $[0, 2\pi]^2$, $32 \times 32$ cells and one cell in $z$,
$\nu = 0.01$, explicit diffusion, single task. The run stops at $t = 1$.

```julia
using JNavierStokes

sim = Sim(n = (32, 32, 1), L = (2π, 2π, π/16), ν = 1/100, init = :taylor_green_2d, along = :z,
          ranks = (1, 1), stop = (t = 1.0,))
run!(sim)
```


---
Source: [`examples/tgv2d/tgv2d.jl`](../../../examples/tgv2d/tgv2d.jl)
