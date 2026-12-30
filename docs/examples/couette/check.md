# Plane Couette flow: check

Reads the outputs of `couette.jl` (see that file for the setup).

The steady solution is $u = z$.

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
Source: [`examples/couette/check.jl`](../../../examples/couette/check.jl)
