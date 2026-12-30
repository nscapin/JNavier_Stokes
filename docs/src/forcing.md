# Bulk velocity forcing

A flow driven at constant flow rate needs a uniform body force $f_c$ in each forced direction
$c$. Two ways of computing it are available.

- Bulk-mean correction (default): in each Runge-Kutta substage the velocity is shifted by
  $f_c = U_c^\text{target} - \langle u_c \rangle$, the difference between the prescribed bulk
  velocity `velf` and the current volume average (with implicit diffusion the shift goes into
  the right-hand side of the Helmholtz solve).
- Wall-shear-stress forcing (`is_bulk_forcing_wall_shear`): $f_c$ is computed from the wall
  shear stresses so that it cancels the momentum the walls (and `bforce`) add or remove over the
  substage, with the same Runge-Kutta weights used for the momentum equation.

In both cases the increments are accumulated over the time step and give the mean pressure
gradient needed to keep the flow rate fixed.
## Bulk-mean correction

$w$ lives on the $z$ faces, so its control volumes have height $\Delta z^c$ (`vol_c`); the other
components use the cell heights (`vol_f`). `add_forcing!` adds the constant `f` to the interior of
every forced component.

```julia
bulk_forcing(u, forced, velf, g) =
    ntuple(d -> forced[d] ? velf[d] - bulk_mean(u[d], d == 3 ? g.vol_c : g.vol_f, g) : 0.0, 3)

add_forcing!(u, forced, f, g) = @foreach_dimension forced[dim_x] && add_const!(u.x, f[dim_x], interior(g))
```

## Wall shear stress

`wall_stress` returns `tau[ib, d, c]`, the viscous stress $\nu\,\partial u_c/\partial x_d$ of each
tangential component $c \ne d$ averaged over the wall normal to $d$; `ib = 1` is the upper wall
and `ib = 2` the lower one. Directions periodic for the pressure have no walls and stay zero.
Each task adds the part of the wall it owns, then the sum over the tasks gives the average.

```julia
function wall_stress(u, cmpt, g, cbcpre, visc)
    m, t = Metric(g), zeros(2, 3, 3)
    foreach_boundary(g) do d, side
        cbcpre[1, d]*cbcpre[2, d] == "PP" && return
        for c in 1:3
            c != d && cmpt[c] && (t[3 - side, d, c] = wall_mean(u[c], m, g, c, d, side, visc))
        end
    end
    MPI.Allreduce!(t, +, g.comm)
    t
end
```

The wall gradient is the one-sided difference between the first interior value and the ghost
value, divided by the distance between the two centres across the wall face (`hc` at the face).
The sign is $a_\text{interior} - a_\text{ghost}$ on both walls, so a flow moving in the positive
direction gives a positive stress on both. Each term is weighted by its face area
$1/(h_{t_1} h_{t_2})$ over the wall area $l_{t_1} l_{t_2}$, $t_1, t_2$ the tangential
directions; along $z$ the width of a $w$ face is $\Delta z^c$, hence `hc` for $c = 3$.

```julia
function wall_mean(a, m, g, c, d, side, visc)
    n, l, ed = g.n, g.l, unit[d]
    t1, t2 = d == 1 ? (2, 3) : d == 2 ? (1, 3) : (1, 2)
    r = ntuple(q -> q != d ? (2:n[q]+1) : side == 1 ? (2:2) : (n[q]+1:n[q]+1), 3)
    h(q, I) = q == 3 && c == 3 ? hc(m, 3, I) : hf(m, q, I)
    s = 0.0
    @foreach reduction(+:s) r begin
        J = side == 1 ? I - ed : I + ed
        s += ((a[I] - a[J])*hc(m, d, side == 1 ? J : I)*visc)/(h(t1, I)*h(t2, I)*l[t1]*l[t2])
    end
    s
end
```

## Forcing from the wall shear stress

Over a substage with weights $\gamma\,\Delta t$ (`f1`) and $\rho\,\Delta t$ (`f2`), the walls
change the bulk momentum in direction $c$ by
$-\sum_d (\gamma\,\Delta t\,\tau_{dc} + \rho\,\Delta t\,\tau^o_{dc})$, with $\tau_{dc}$ the stress
summed over the two walls normal to $d$ and divided by $l_d$ (`tw`, the current substage, and
`two`, the previous one), and `bforce` adds $(\gamma + \rho)\Delta t\,b_c$. The explicit forcing
removes both:
$$ f_c = -(\gamma + \rho)\Delta t\, b_c + \sum_d \left(\gamma\,\Delta t\,\tau_{dc} + \rho\,\Delta t\,\tau^o_{dc}\right). $$

With implicit diffusion and walls along $z$ the forcing is applied after the Helmholtz solve
$(1 + \alpha L_z)\,u^\text{new} = \text{rhs}$, $\alpha = -\tfrac12 \nu (\gamma + \rho)\Delta t$.
Adding a constant $f$ to the right-hand side is the same as adding $f\,g(z)$ to the solution,
with $(1 + \alpha L_z) g = 1$ and $g = 0$ at the walls. $g$ depends only on the stage, so it is
computed once per stage (on the global $z$ grid, Thomas algorithm) and cached with its mean
$\bar g$; it is recomputed when $\Delta t$ changes. The $x$, $y$ walls stay explicit as above;
the $z$ walls are treated like the implicit diffusion, i.e. Crank-Nicolson, with the average of
the stress at the start of the substage and the stress of the solved field `tau_i`. The constant
is divided by $\bar g$ so that the bulk increment is the required one. Only $u$ and $v$ receive
this forcing.

```julia
mutable struct WallStress
    tau::Array{Float64,3}; tauo::Array{Float64,3}
    alpha_s::Vector{Float64}; gmean_s::Vector{Float64}; gg::Vector{Vector{Float64}}
end

WallStress() = WallStress(zeros(2, 3, 3), zeros(2, 3, 3), fill(floatmax(), 3), zeros(3), [Float64[] for _ in 1:3])

function wall_stress_forcing!(ws, irk, rkc, dt, u, prm, g)
    f1, f2 = rkc[1]*dt, rkc[2]*dt
    f12 = f1 + f2
    l = g.l
    sumt(t, d) = (t[1, d] + t[2, d])/l[d]
    tw = [sumt(view(ws.tau, :, :, c), d) for d in 1:3, c in 1:3]
    two = [sumt(view(ws.tauo, :, :, c), d) for d in 1:3, c in 1:3]
    forced = prm.is_forced
    f = zeros(3)
    if !(prm.is_impdiff && prm.cbcpre[1, 3]*prm.cbcpre[2, 3] != "PP")
        for d in 1:3
            forced[d] || continue
            f[d] = 0.0 - f12*prm.bforce[d] + (f1*(tw[1, d] + tw[2, d] + tw[3, d]) + f2*(two[1, d] + two[2, d] + two[3, d]))
        end
        add_forcing!(u, forced, f, g)
        return Tuple(f)
    end
    # walls along z with implicit diffusion: forcing as f*g(z), (1 + alpha*lap_z) g = 1
    alpha = -0.5*prm.visc*((rkc[1] + rkc[2])*dt)
    if abs(alpha - ws.alpha_s[irk]) > 0
        ws.alpha_s[irk] = alpha
        ng3 = g.ng[3]; hzc, hzf = g.hzc_glob, g.hzf_glob    # global, 0:ng+1 -> 1:ng+2
        aa = [alpha*hzf[k+1]*hzc[k] for k in 1:ng3]
        cc = [alpha*hzf[k+1]*hzc[k+1] for k in 1:ng3]
        bb = @. 1 - aa - cc
        bb[1] = bb[1] - aa[1]; bb[ng3] = bb[ng3] - cc[ng3]
        gz = ones(ng3)
        for k in 2:ng3
            m = aa[k]/bb[k-1]
            bb[k] = bb[k] - m*cc[k-1]
            gz[k] = gz[k] - m*gz[k-1]
        end
        gz[ng3] = gz[ng3]/bb[ng3]
        for k in ng3-1:-1:1
            gz[k] = (gz[k] - cc[k]*gz[k+1])/bb[k]
        end
        s = 0.0
        for k in 1:ng3
            s += gz[k]/hzf[k+1]
        end
        ws.gmean_s[irk] = s/l[3]
        ws.gg[irk] = [0.0; gz[g.lo[3]:g.lo[3]+g.n[3]-1]; 0.0]
    end
    # z ghosts of the solved u, v for the wall stress tau_i
    @foreach_dimension x|y forced[dim_x] && boundary!(g, u.x => g.bc_vel[dim_x]; dirs = 3:3, halo = false)
    tau_i = wall_stress(u, forced, g, prm.cbcpre, prm.visc)
    for d in 1:3
        forced[d] || continue
        f[d] = (0.0 - f12*prm.bforce[d] + (f1*(tw[1, d] + tw[2, d]) + f2*(two[1, d] + two[2, d])) +
                0.5*f12*(tw[3, d] + (tau_i[1, 3, d] + tau_i[2, 3, d])/l[3]))/ws.gmean_s[irk]
    end
    @foreach_dimension x|y forced[dim_x] && add_profile_z!(u.x, f[dim_x], ws.gg[irk], interior(g))
    Tuple(f)
end
```


---
Source: [`src/forcing.jl`](../../src/forcing.jl)
