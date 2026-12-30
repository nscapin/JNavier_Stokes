# Automatic differentiation through the stencil operators

The operators of `src/stencil.jl` and the iterators do not fix the number type, so they also run
on the dual numbers of [ForwardDiff](https://github.com/JuliaDiff/ForwardDiff.jl): a dual number
carries a value and its derivative, and every operation updates both. Running the code once on
duals gives the result and its exact derivative, with no finite-difference step to choose.

The test: a periodic field on an $n \times n$ grid of spacing $h = 2\pi/n$, the face velocity
$u = \sin x \cos y$, advanced by explicit diffusion only,

$$
u^{m+1} = u^m + \Delta t\, \nu\, \nabla_h^2 u^m ,
$$

with the same second-order Laplacian as the solver. We differentiate the final energy
$E = \sum u^2$ with respect to the viscosity $\nu$.

The answer is known exactly. The mode is an eigenvector of the discrete Laplacian with
eigenvalue $\lambda = -2\,(2 - 2\cos h)/h^2$, so every step multiplies it by
$g = 1 + \Delta t\, \nu \lambda$ and, after $N$ steps,

$$
E = E_0\, g^{2N}, \qquad \frac{dE}{d\nu} = 2N E_0\, g^{2N-1} \Delta t\, \lambda .
$$

Run with `julia --project=examples/autodiff examples/autodiff/autodiff.jl`.

```julia
using JNavierStokes, ForwardDiff, Printf
using JNavierStokes: Metric, diffusion
```

Ghost layers in x and y from the opposite side of the domain.

```julia
function periodic!(a)
    a[1, :, :] .= a[end-1, :, :]; a[end, :, :] .= a[2, :, :]
    a[:, 1, :] .= a[:, end-1, :]; a[:, end, :] .= a[:, 2, :]
    a
end
```

The array type follows the type of `nu`: Float64 for a plain run, a dual number for ForwardDiff.
One cell along z, with unit metric there; array index i is the grid index i - 1.

```julia
function energy(nu; n = 32, dt = 1e-3, nstep = 200)
    h = 2pi/n
    m = Metric(1/h, 1/h, ones(3), ones(3), ones(3), ones(3))
    u = zeros(typeof(nu), n + 2, n + 2, 3)
    du = similar(u)
    r = (2:n+1, 2:n+1, 2:2)
    @foreach r u[I] = sin((i - 1)*h)*cos((j - 1.5)*h)
    for _ in 1:nstep
        periodic!(u)
        @foreach r begin
            du[I] = 0
            @foreach_dimension x|y du[I] += diffusion(u, m, I, dim_x, false, nu)
        end
        @foreach r u[I] += dt*du[I]
    end
    e = zero(nu)
    @foreach reduction(+:e) r e += u[I]^2
    e
end

function exact(nu; n = 32, dt = 1e-3, nstep = 200)
    h = 2pi/n
    lam = -2*(2 - 2cos(h))/h^2
    e0 = sum(sin((i - 1)*h)^2*cos((j - 1.5)*h)^2 for i in 2:n+1, j in 2:n+1)
    g = 1 + dt*nu*lam
    e0*g^(2nstep), 2nstep*e0*g^(2nstep - 1)*dt*lam
end
```

## Result

The automatic derivative agrees with the exact one to round-off; the centred finite difference
carries its truncation and cancellation error.

```julia
nu = 0.1
e, dexact = exact(nu)
dad = ForwardDiff.derivative(energy, nu)
eps_fd = 1e-4
dfd = (energy(nu + eps_fd) - energy(nu - eps_fd))/(2eps_fd)

@printf("energy             %.15e   exact %.15e\n", energy(nu), e)
@printf("dE/dnu  autodiff   %.15e   rel. error %.1e\n", dad, abs(dad - dexact)/abs(dexact))
@printf("dE/dnu  finite d.  %.15e   rel. error %.1e\n", dfd, abs(dfd - dexact)/abs(dexact))
@printf("dE/dnu  exact      %.15e\n", dexact)
```


---
Source: [`examples/autodiff/autodiff.jl`](../../../examples/autodiff/autodiff.jl)
