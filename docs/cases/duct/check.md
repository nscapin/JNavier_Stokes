# Laminar flow in a square duct

Fully developed laminar flow along $x$ in a duct of square section, side $h = 1$, walls at $y = 0, 1$
and $z = 0, 1$, periodic in $x$; $\nu = 1$, grid $4 \times 32 \times 32$. The bulk velocity is held
at $U = 1$ by the bulk forcing (`is_forced`, `velf`), which adjusts a uniform pressure gradient at
every step. The run starts from rest and stops at $t = 1$, with explicit diffusion.

The pressure gradient of the steady flow follows from the series solution for the rectangular
duct; for a square section

$$ -\frac{dp}{dx} = \frac{12\,\nu U}{h^2 S}, \qquad S = 1 - \frac{192}{\pi^5} \sum_{n\ \mathrm{odd}} \frac{\tanh(n\pi/2)}{n^5} . $$

The run uses 4 MPI tasks.

```julia
const NP = 4
```

The sum is truncated at $n = 99$; the neglected terms add up to less than $10^{-9}$.
The last line of `forcing.out` holds the time, the body force (3 values), the mean pressure gradient
(3) and the bulk velocities (3): column 5 is $-dp/dx$ and column 8 the bulk velocity in $x$. The
pressure gradient must agree within 1 % (the discretization error on 32 cells per side); the bulk
velocity is imposed by the forcing and must equal 1 to round-off.

```julia
function check(d)
    S = 1 - 192/pi^5*sum(tanh(n*pi/2)/n^5 for n in 1:2:99)
    f = lastrow(joinpath(d, "forcing.out"))
    [compare("-dp/dx", abs(f[5]), 12/S; rtol = 1e-2), compare("bulk velocity", f[8], 1.0; rtol = 1e-12)]
end
```


---
Source: [`cases/duct/check.jl`](../../../cases/duct/check.jl)
