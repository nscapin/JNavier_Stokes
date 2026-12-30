# Steady conduction of two scalars

Two scalars diffuse in a fluid at rest between two walls at $z = 0$ and $z = 1$, periodic in $x$ and
$y$, on an $8 \times 8 \times 32$ grid. Diffusion is implicit in all directions (`is_impdiff = T`).
Both scalars start from zero and the run stops at $t = 3$, when the transients have died out.

The first scalar has diffusivity 1, $s = -1/2$ at $z = 0$ and $s = 1/2$ at $z = 1$; its steady
profile is linear,

$$ s_1 = z - \tfrac12 . $$

The second has diffusivity $\kappa = 2$ (`alphai = 0.5`), a uniform source $q = 1$, $s = 0$ at
$z = 0$ and no flux at $z = 1$. The steady state of $\kappa s'' + q = 0$ with these conditions is

$$ s_2 = \frac{1}{2}\left(z - \frac{z^2}{2}\right). $$

The run uses 4 MPI tasks.

```julia
const NP = 4
```

Both scalars are compared with the exact profiles at the cell centres of the last checkpoint. A
linear profile is reproduced exactly by the discrete operator and its boundary conditions, so $s_1$
must match to round-off ($10^{-10}$). The quadratic $s_2$ is not exact for the discrete boundary
closures; the tolerance $2 \times 10^{-4}$ allows for that discretization error on 32 cells.

```julia
function check(d)
    s1, _, _ = field(d, "s_001"); s2, _, _ = field(d, "s_002"); _, _, zc, _ = zgrid(d)
    e1 = maximum(abs(s1[i, j, k] - (zc[k] - 0.5)) for i in axes(s1, 1), j in axes(s1, 2), k in axes(s1, 3))
    e2 = maximum(abs(s2[i, j, k] - (zc[k] - zc[k]^2/2)/2) for i in axes(s2, 1), j in axes(s2, 2), k in axes(s2, 3))
    [compare("max|s1 - exact|", e1, 0.0; atol = 1e-10), compare("max|s2 - exact|", e2, 0.0; atol = 2e-4)]
end
```


---
Source: [`cases/conduction/check.jl`](../../../cases/conduction/check.jl)
