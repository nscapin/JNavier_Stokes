# Three-dimensional Taylor-Green vortex: check

Reads the outputs of `tgv3d.jl` (see that file for the setup). There is no exact solution at this
resolution: the case is a regression test.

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
Source: [`examples/tgv3d/check.jl`](../../../examples/tgv3d/check.jl)
