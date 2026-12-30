# Two-dimensional Taylor-Green vortex, implicit diffusion: check

Reads the outputs of `tgv2d_imp.jl` (see that file for the setup).

The nonlinear terms balance the pressure gradient, so the vortices keep their shape and decay by
viscosity only. For unit wavenumber the exact solution is

$$ u = \cos x \sin y\, e^{-2\nu t}, \qquad v = -\sin x \cos y\, e^{-2\nu t} . $$
Both velocity components are compared with the exact solution at their own staggered positions
($u$ at $x_i = i\,\Delta x$, $y_j = (j - 1/2)\,\Delta y$; $v$ at the cell centre in $x$ and the face in
$y$) at the time stored in the checkpoint. The tolerance $2 \times 10^{-4}$ is set for 32 points per
wavelength.

```julia
function check(d)
    u, t, _ = field(d, "u"); v, _, _ = field(d, "v")
    ng, l = geometry(d); dx, dy = l[1]/ng[1], l[2]/ng[2]
    a = exp(-2*0.01*t)
    eu = maximum(abs(u[i, j, 1] - cos(i*dx)*sin((j - 0.5)*dy)*a) for i in 1:ng[1], j in 1:ng[2])
    ev = maximum(abs(v[i, j, 1] + sin((i - 0.5)*dx)*cos(j*dy)*a) for i in 1:ng[1], j in 1:ng[2])
    [compare("max|u - exact|", eu, 0.0; atol = 2e-4), compare("max|v - exact|", ev, 0.0; atol = 2e-4)]
end
const NP = 2
```


---
Source: [`examples/tgv2d_imp/check.jl`](../../../examples/tgv2d_imp/check.jl)
