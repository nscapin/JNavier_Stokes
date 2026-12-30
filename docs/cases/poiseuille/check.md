# Plane Poiseuille flow

Laminar flow along $x$ between two walls at $z = 0$ and $z = h = 1$, periodic in $x$ and $y$,
$\nu = 1$, on an $8 \times 8 \times 32$ grid. The bulk velocity is held at $U = 1$ by the bulk
forcing (`is_forced`, `velf`), which adjusts a uniform pressure gradient at every step. The run
starts from rest, uses explicit diffusion and stops at $t = 2$, two viscous times $h^2/\nu$. The
steady solution is

$$ u = 6 U \frac{z}{h}\left(1 - \frac{z}{h}\right), \qquad -\frac{dp}{dx} = \frac{12\,\nu U}{h^2} = 12 . $$

The run uses 4 MPI tasks.

```julia
const NP = 4
```

The velocity is compared at all cell centres, within $2 \times 10^{-3}$ (0.2 % of the bulk
velocity). The mean pressure gradient, column 5 of the last line of `forcing.out`, must be within
0.5 % of 12. The bulk velocity, column 8, is imposed by the forcing and must be 1 to round-off.

```julia
function check(d)
    u, _, _ = field(d, "u"); _, _, zc, _ = zgrid(d)
    e = maximum(abs(u[i, j, k] - 6*zc[k]*(1 - zc[k])) for i in axes(u, 1), j in axes(u, 2), k in axes(u, 3))
    f = lastrow(joinpath(d, "forcing.out"))       # time, bforce(3), mean pressure gradient(3), bulk velocity(3)
    [compare("max|u - exact|", e, 0.0; atol = 2e-3), compare("-dp/dx", abs(f[5]), 12.0; rtol = 5e-3),
     compare("bulk velocity", f[8], 1.0; rtol = 1e-12)]
end
```


---
Source: [`cases/poiseuille/check.jl`](../../../cases/poiseuille/check.jl)
