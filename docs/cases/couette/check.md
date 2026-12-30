# Plane Couette flow

Flow between a wall at rest at $z = 0$ and a wall moving at $u = 1$ at $z = 1$, periodic in $x$ and
$y$, $\nu = 1$, on a $4 \times 4 \times 32$ grid. The fluid starts from rest; diffusion is implicit
in $z$ only (`is_impdiff_1d = T`), and the run stops at $t = 4$, by which time the start-up
transient (time scale $L^2/\nu = 1$) has decayed. The steady solution is

$$ u = z . $$

The run uses 4 MPI tasks.

```julia
const NP = 4
```

A linear profile is exact for the discrete operator and its boundary conditions, so the largest
difference over the cell centres must be at round-off level, $10^{-10}$.

```julia
function check(d)
    u, _, _ = field(d, "u"); _, _, zc, _ = zgrid(d)
    e = maximum(abs(u[i, j, k] - zc[k]) for i in axes(u, 1), j in axes(u, 2), k in axes(u, 3))
    [compare("max|u - z|", e, 0.0; atol = 1e-10)]
end
```


---
Source: [`cases/couette/check.jl`](../../../cases/couette/check.jl)
