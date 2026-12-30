# Laminar flow in a square duct: check

Reads the outputs of `duct.jl` (see that file for the setup).

The pressure gradient of the steady flow follows from the series solution for the rectangular
duct; for a square section

$$ -\frac{dp}{dx} = \frac{12\,\nu U}{h^2 S}, \qquad S = 1 - \frac{192}{\pi^5} \sum_{n\ \mathrm{odd}} \frac{\tanh(n\pi/2)}{n^5} . $$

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
Source: [`examples/duct/check.jl`](../../../examples/duct/check.jl)
