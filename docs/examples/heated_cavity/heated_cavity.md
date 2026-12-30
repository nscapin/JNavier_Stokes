# Differentially heated cavity, Ra = 10^4

Natural convection in a square cavity of side $L = 1$: the wall $x = 0$ is held at $s = -1/2$, the
wall $x = 1$ at $s = 1/2$, top and bottom are adiabatic, all walls are no-slip. The flow is
two-dimensional in the $x$-$z$ plane, $32 \times 32$ cells and one periodic cell in $y$. The tracer
$s$ is the temperature and acts through the Boussinesq term, with gravity along $-z$ and $\beta = 1$.

Lengths are scaled with $L$, velocities with the free-fall velocity $\sqrt{g\beta\Delta T L}$ and
temperatures with $\Delta T = 1$. Then the viscosity and the diffusivity are

$$ \nu = \sqrt{Pr/Ra}, \qquad \kappa = \frac{1}{\sqrt{Ra\,Pr}}, $$

with $\sqrt{Ra/Pr} = 118.678\ldots$ and $\sqrt{Ra\,Pr} = 84.261\ldots$ for $Ra = 10^4$, $Pr = 0.71$.
The run starts at rest from the conduction profile, linear in $x$, uses explicit diffusion and stops
at $t = 150$, in the steady state. It runs on a single task.

```julia
using JNavierStokes

sim = Sim(n = (32, 1, 32), L = (1, 1/32, 1), ν = 1/118.678165819,
          bc = (x = wall(), z = wall()), gravity = (0, 0, -1),
          tracers = [Tracer(κ = 1/84.2614977318, init = :linear_x,
                            bc = (x = (dirichlet(-0.5), dirichlet(0.5)), z = neumann(0.0)))],
          boussinesq = 1.0, ranks = (1, 1), stop = (t = 150.0,))
run!(sim)
```


---
Source: [`examples/heated_cavity/heated_cavity.jl`](../../../examples/heated_cavity/heated_cavity.jl)
