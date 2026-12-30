# Lid-driven cavity: check

Reads the outputs of `cavity.jl` (see that file for the setup).

The reference is the horizontal velocity on the vertical centreline $x = 1/2$ from Ghia, Ghia & Shin,
J. Comput. Phys. 48 (1982), table I, listed below as $(z, u)$ pairs.

```julia
const NP = 4
const GHIA = [(0.0000, 0.00000), (0.0547, -0.03717), (0.0625, -0.04192), (0.0703, -0.04775), (0.1016, -0.06434),
              (0.1719, -0.10150), (0.2813, -0.15662), (0.4531, -0.21090), (0.5000, -0.20581), (0.6172, -0.13641),
              (0.7344, 0.00332), (0.8516, 0.23151), (0.9531, 0.68717), (0.9609, 0.73722), (0.9688, 0.78871),
              (0.9766, 0.84123), (1.0000, 1.00000)]
```

The $u$ faces of index `ng[1]÷2` lie on $x = 1/2$, so no interpolation in $x$ is needed. Along $z$
the cell-centre values are completed with the wall values (0 at the bottom, 1 at the lid) and
interpolated linearly to the heights of the table. The largest difference must stay below
$5 \times 10^{-3}$, half a percent of the lid velocity, which covers the discretization error of a
$32 \times 32$ grid and of the linear interpolation.

```julia
function check(d)
    u, _, _ = field(d, "u"); ng, _ = geometry(d); _, _, zc, _ = zgrid(d)
    z = [0.0; zc; 1.0]; uc = [0.0; u[ng[1]÷2, 1, :]; 1.0]   # u face at x = 0.5, wall values added
    e = maximum(abs(interp(z, uc, zg) - ug) for (zg, ug) in GHIA)
    [compare("max|u - Ghia|", e, 0.0; atol = 5e-3)]
end
```


---
Source: [`examples/cavity/check.jl`](../../../examples/cavity/check.jl)
