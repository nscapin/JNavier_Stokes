# Three-dimensional Taylor-Green vortex, Re = 1600

The periodic box $[0, 2\pi]^3$ on $32^3$ cells, started from

$$ u = \sin x \cos y \cos z, \qquad v = -\cos x \sin y \cos z, \qquad w = 0 , $$

with $Re = 1600$ (`visci`), explicit diffusion, 2 x 2 MPI tasks, up to $t = 5$. At this resolution
the flow is far from resolved, and there is no exact solution to compare with. The case is a
regression test: it guards the whole time step (advection, projection, decomposition) against
unintended changes.

```julia
const NP = 4
```

Global quantities of the final checkpoint are compared with the values stored in `ref.txt`, written
by the test runner with `--regen`: the time and the number of steps, the kinetic energy (half the
mean of $u^2 + v^2 + w^2$ over the cells, each component at its own faces), the largest $|u|$ and the
rms of the pressure fluctuation. The step count must match exactly and the time to $10^{-12}$; the
other quantities to a relative $10^{-9}$, which leaves room for round-off differences while
any change of the scheme shows up.

```julia
function check(d)
    u, _, _ = field(d, "u"); v, _, _ = field(d, "v"); w, _, _ = field(d, "w"); p, t, n = field(d, "p")
    ke = 0.5*(sum(abs2, u) + sum(abs2, v) + sum(abs2, w))/length(u)
    prms = sqrt(sum(abs2, p .- sum(p)/length(p))/length(p))
    [regress("time", t; rtol = 1e-12), regress("steps", n; rtol = 0.0), regress("kinetic energy", ke; rtol = 1e-9),
     regress("max|u|", maximum(abs, u); rtol = 1e-9), regress("rms p", prms; rtol = 1e-9)]
end
```


---
Source: [`cases/tgv3d/check.jl`](../../../cases/tgv3d/check.jl)
