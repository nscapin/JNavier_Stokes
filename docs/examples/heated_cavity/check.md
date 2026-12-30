# Differentially heated cavity: check

Reads the outputs of `heated_cavity.jl` (see that file for the setup).

The reference is de Vahl Davis, Int. J. Numer. Meth. Fluids 3 (1983): mean Nusselt number 2.243 and
largest vertical velocity on the horizontal mid-line 19.617 $\kappa/L$.
Three checks. The Nusselt number at the cold wall must be within 3 % of 2.243. In the steady state
the heat that enters through one wall leaves through the other, the horizontal walls being
adiabatic, so the two Nusselt numbers must agree to $10^{-4}$. The largest $|w|$ on $z = 1/2$ (the $w$
faces of index `ng[3]÷2`), divided by $\kappa$ to express it in units of $\kappa/L$, must be within
4 % of 19.617. A $32 \times 32$ grid is coarse for the thermal boundary layers at this Rayleigh
number, and the tolerances are set for that resolution.

```julia
function check(d)
    # wall gradient from the wall value and the first two cell centres (second order):
    # ds/dx(0) = (-8 s_w + 9 s_1 - s_2)/(3 dx); Nu = -ds/dx averaged over the wall, since dT = L = 1
    s, _, _ = field(d, "s_001"); w, _, _ = field(d, "w"); ng, l = geometry(d)
    dx = l[1]/ng[1]; n = ng[1]; kappa = 1/84.2614977318
    nu0 = sum(-(-8*(-0.5) + 9*s[1, 1, k] - s[2, 1, k])/(3*dx) for k in 1:ng[3])/ng[3]
    nu1 = sum(-(-8*0.5 + 9*s[n, 1, k] - s[n-1, 1, k])/(3*dx) for k in 1:ng[3])/ng[3]
    wmax = maximum(abs.(w[:, 1, ng[3]÷2]))/kappa
    [compare("Nusselt, wall x = 0", abs(nu0), 2.243; rtol = 3e-2), compare("Nusselt, wall x = 1", abs(nu1), abs(nu0); rtol = 1e-4),
     compare("max|w| at z = 1/2", wmax, 19.617; rtol = 4e-2)]
end
```


---
Source: [`examples/heated_cavity/check.jl`](../../../examples/heated_cavity/check.jl)
