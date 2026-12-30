# Kernels of the time step

The pointwise work of one Runge-Kutta stage. Every kernel loops over a range `r` of array
indices, usually the interior of the local block (array index = grid index + 1, one ghost layer),
and uses the operators of `stencil.jl`.

The momentum equation is advanced with the three-stage low-storage scheme

$$
\mathbf u^{k} = \mathbf u^{k-1} + \gamma_k \Delta t\, \mathbf R^{k-1} + \zeta_k \Delta t\, \mathbf R^{k-2}
  + (\gamma_k + \zeta_k) \Delta t \left( \mathbf f - \nabla p^{k-1} \right),
$$

where $\mathbf R$ holds advection and the explicit part of the diffusion, $\mathbf f$ the body
forces, and in the code `f1` $= \gamma_k \Delta t$, `f2` $= \zeta_k \Delta t$, `f12` $=$ `f1 + f2`.
The diffusion can be treated explicitly, or with a Crank-Nicolson average over the stage,
either in all three directions or in $z$ only. The mode is a type parameter, so each variant is
compiled without branches in the loop:

- `Val(:exp)`: everything in `rhs`;
- `Val(:imp)`: advection in `rhs`, the full diffusion in `dif`;
- `Val(:imp1d)`: advection and the $x$, $y$ diffusion in `rhs`, the $z$ diffusion in `dif`.
## Momentum

`momentum_rhs!` evaluates, for each face component, the advection term (summed over the three
directions) and the diffusion split into a horizontal part `dh_x` and a vertical part `dz_x`,
then stores them according to the mode. The `stag` argument of `diffusion` is true along the
direction normal to the face (`dim_x == d`). All three components are computed before anything
is stored, so the loads and the stores form two separate groups in the vectorized loop.

```julia
function momentum_rhs!(rhs, dif, u, m, nu, ::Val{M}, r) where M
    @foreach r begin
        @foreach_dimension begin           # all loads first, then the stores
            a_x = -advection(u, m, I, dim_x, 1) - advection(u, m, I, dim_x, 2) - advection(u, m, I, dim_x, 3)
            dh_x = diffusion(u.x, m, I, 1, dim_x == 1, nu) + diffusion(u.x, m, I, 2, dim_x == 2, nu)
            dz_x = diffusion(u.x, m, I, 3, dim_x == 3, nu)
        end
        @foreach_dimension begin
            if M === :exp
                rhs.x[I] = a_x + dh_x + dz_x
            elseif M === :imp
                rhs.x[I] = a_x; dif.x[I] = dh_x + dz_x
            else
                rhs.x[I] = a_x + dh_x; dif.x[I] = dz_x
            end
        end
    end
end
```

`rk_stage!` is the update above, with the old pressure gradient on the face and the constant body
force `bf`. With `buoy = (s, gravity, beta)` it adds the Boussinesq buoyancy $-\beta s\, \mathbf g$,
with the scalar $s$ averaged from the two cells sharing the face. With implicit diffusion
(`IMP`) the diffusion of $\mathbf u^{k-1}$ is added with the full weight `f12`; half of it is
removed again in `helmholtz_rhs!`.

```julia
function rk_stage!(u, rhs, rhs0, dif, p, f1, f2, f12, bf, m, buoy, ::Val{IMP}, r) where IMP
    @foreach r begin
        @foreach_dimension begin
            u.x[I] = u.x[I] + f1*rhs.x[I] + f2*rhs0.x[I] + f12*(bf[dim_x] - hc(m, dim_x, I)*dfw(p, I, e_x))
            buoy === nothing || (u.x[I] = u.x[I] - f12*buoy[2][dim_x]*buoy[3]*0.5*(buoy[1][I + e_x] + buoy[1][I]))
            IMP && (u.x[I] = u.x[I] + f12*dif.x[I])
        end
    end
end
```

Right-hand side of the Helmholtz equations of the implicit diffusion. With $D$ the implicit part
of the diffusion operator, the stage reads

$$
\left(1 - \tfrac12 \Delta t_k D\right) \mathbf u^{*} = \mathbf u^{k-1} + \dots + \tfrac12 \Delta t_k D \mathbf u^{k-1},
$$

with $\Delta t_k$ = `f12`; after `rk_stage!` it only remains to take away half of $\Delta t_k D \mathbf u^{k-1}$.
The bulk forcing `f` (one constant per component) is added here too.

```julia
function helmholtz_rhs!(u, dif, f12, f, r)
    @foreach_face r u.x[I] = (u.x[I] - 0.5*f12*dif.x[I]) + f[dim_x]
end
```

## Pressure projection

The correction $\phi$ solves $\nabla^2 \phi = \nabla \cdot \mathbf u^* / \Delta t_k$, with `dti`
$= 1/\Delta t_k$. Then $\mathbf u^k = \mathbf u^* - \Delta t_k \nabla \phi$.

```julia
divergence!(phi, u, dti, m, r) = @foreach r phi[I] = divergence(u, m, I)*dti
```

`project!` is also called on ranges that include the ghost layers; the test on `I[dim_x]` skips
the last layer normal to each face component, where `phi[I + e_x]` does not exist.

```julia
function project!(u, phi, dt, m, r)
    @foreach_face r I[dim_x] < size(phi, dim_x) && (u.x[I] = u.x[I] - dt*hc(m, dim_x, I)*dfw(phi, I, e_x))
end
```

With explicit diffusion the pressure is simply $p^k = p^{k-1} + \phi$. With implicit diffusion,
the pressure that goes with the Crank-Nicolson stage is
$p^k = p^{k-1} + \phi + \alpha \nabla^2 \phi$, with `alpha` $= -\tfrac12 \nu \Delta t_k$; for the
$z$-only scheme (`oned`) the Laplacian has only its $z$ part.

```julia
function pressure_update!(p, phi, r)
    @foreach r p[I] = p[I] + phi[I]
end

function pressure_update_imp!(p, phi, m, alpha, oned, r)
    @foreach r begin
        lap = 0.0
        oned || @foreach_dimension x|y lap += diffusion(phi, m, I, dim_x, false, 1.0)
        p[I] = p[I] + phi[I] + alpha*(lap + diffusion(phi, m, I, dim_z, false, 1.0))
    end
end
```

## Scalars

The same steps for a cell-centred scalar $s$ with diffusivity `alpha`: right-hand side split by
mode (`ds` explicit, `dsd` the implicit diffusion), the stage update with a constant source
`src`, and the right-hand side of the Helmholtz equation.

```julia
function scalar_rhs!(ds, dsd, u, s, m, alpha, ::Val{M}, r) where M
    @foreach r begin
        a = 0.0; dh = 0.0
        @foreach_dimension a += advection_cell(s, u, m, I, dim_x)
        @foreach_dimension x|y dh += diffusion(s, m, I, dim_x, false, alpha)
        dz = diffusion(s, m, I, dim_z, false, alpha)
        if M === :exp
            ds[I] = a + dh + dz
        elseif M === :imp
            ds[I] = a; dsd[I] = dh + dz
        else
            ds[I] = a + dh; dsd[I] = dz
        end
    end
end

function scalar_stage!(s, ds, dso, dsd, f1, f2, f12, src, ::Val{IMP}, r) where IMP
    @foreach r begin
        s[I] = s[I] + f1*ds[I] + f2*dso[I] + f12*src
        IMP && (s[I] = s[I] + f12*dsd[I])
    end
end
```

Small helpers: the Helmholtz right-hand side of a scalar, a constant added everywhere, and a
profile in $z$ (indexed by the array index `k`) added with the factor `c`.

```julia
helmholtz_rhs_scalar!(s, dsd, f12, r) = @foreach r s[I] = s[I] - 0.5*f12*dsd[I]
add_const!(a, c, r) = @foreach r a[I] = a[I] + c
add_profile_z!(a, c, prof, r) = @foreach r a[I] = a[I] + c*prof[k]
```


---
Source: [`src/kernels.jl`](../../src/kernels.jl)
