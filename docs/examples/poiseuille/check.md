# Plane Poiseuille flow: check

Reads the outputs of `poiseuille.jl` (see that file for the setup).

The steady solution is

$$ u = 6 U \frac{z}{h}\left(1 - \frac{z}{h}\right), \qquad -\frac{dp}{dx} = \frac{12\,\nu U}{h^2} = 12 . $$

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
    f = lastrow(joinpath(d, "forcing.out"))       # time, body force(3), mean pressure gradient(3), bulk velocity(3)
    [compare("max|u - exact|", e, 0.0; atol = 2e-3), compare("-dp/dx", abs(f[5]), 12.0; rtol = 5e-3),
     compare("bulk velocity", f[8], 1.0; rtol = 1e-12)]
end
```


---
Source: [`examples/poiseuille/check.jl`](../../../examples/poiseuille/check.jl)
