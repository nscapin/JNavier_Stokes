# Initial conditions

`init_velocity!` and `init_scalar!` fill the velocity, pressure and scalar fields of a new run
from the names `inivel` and `iniscal` of the input; `add_noise!` adds a random perturbation.
Most velocity fields are a one-dimensional profile $u_s(x_n)$ of the streamwise component
along the wall-normal direction, optionally multiplied by a profile along the transverse
direction (ducts), rescaled to a prescribed bulk velocity and perturbed. The others are
analytic periodic solutions (Taylor-Green, Antuono).

Two choices are made for reproducibility, so that the same input always gives the same
field to the last bit: the transcendental functions are the ones of glibc's libm (called
through `ccall`, since Julia's own versions can differ by an ulp), and some constants are
written in single precision and widened to `Float64`. Likewise, the random numbers come from
a generator defined here, and do not depend on the domain decomposition.

```julia
for f in (:sin, :cos, :log, :exp)
    @eval $(Symbol(:c, f))(x::Float64) = ccall(($(QuoteNode(f)), "libm.so.6"), Float64, (Float64,), x)
end
cpow(x::Float64, y::Real) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, Float64(y))
```

## Random perturbations

A xoshiro256** generator. The 32-bit seed is copied into both halves of a 64-bit word, and
the four state words are this word xor-ed with four fixed keys. A double in $[0, 1)$ is made
of the top 53 bits of the output.

```julia
const GF_XOR = (0xbd0c5b6e50c2df49, 0xd46061cd46e1df38, 0xbb4f4d4ed6103544, 0x114a583d0756ad39)

mutable struct NoiseRng
    s::NTuple{4,UInt64}
end

function NoiseRng(iseed::Integer)                   # the same seed in every state word
    u = UInt64(reinterpret(UInt32, Int32(iseed)))
    w = u | (u << 32)
    NoiseRng(ntuple(i -> w ⊻ GF_XOR[i], 4))
end

rotl(x::UInt64, k) = (x << k) | (x >> (64 - k))

function Base.rand(r::NoiseRng)
    s0, s1, s2, s3 = r.s
    res = rotl(s1*5, 7)*9
    t = s1 << 17
    s2 ⊻= s0; s3 ⊻= s1; s1 ⊻= s2; s0 ⊻= s3; s2 ⊻= t; s3 = rotl(s3, 45)
    r.s = (s0, s1, s2, s3)
    Float64(res & (typemax(UInt64) << 11))*0x1p-64
end
```

Uniform noise in $[-\text{norm}, \text{norm}]$ added to `P`, the interior view ($1:n$) of a local
field. Every task draws the numbers of the whole global grid in the same order ($i$ fastest) and
keeps the ones of its own cells, so the field does not depend on the number of tasks.

```julia
function add_noise!(P, ng, lo, iseed, norm)
    r = NoiseRng(iseed)
    n = size(P)
    for k in 1:ng[3], j in 1:ng[2], i in 1:ng[1]
        rn = rand(r)
        ii, jj, kk = i - lo[1] + 1, j - lo[2] + 1, k - lo[3] + 1
        if 1 <= ii <= n[1] && 1 <= jj <= n[2] && 1 <= kk <= n[3]
            P[ii, jj, kk] = P[ii, jj, kk] + 2*(rn - 0.5)*norm
        end
    end
end
```

Rescales `P` (interior view) so that its volume average is `mean`. `ratio[k+1]` is the cell
volume over the domain volume at the local grid index $k$. A field of zero mean is left alone.

```julia
function set_mean!(P, ratio, mean, comm)     # ratio: grid volume ratio, local 0:n+1
    m = 0.0
    @foreach reduction(+:m) axes(P) m += P[I]*ratio[k+1]
    m = MPI.Allreduce(m, +, comm)
    abs(m) > eps() && (P .= P ./ m .* mean)
end
```

## One-dimensional profiles

Functions of the wall-normal coordinate normalised by the profile length, $z \in [0, 1]$,
sampled at the centres `zc[k+1]`, $k = 1, \dots, n$:

- Couette, $\tfrac12(1 - 2z)$ times `norm` (from $+\tfrac12$ to $-\tfrac12$);
- Poiseuille, $6z(1 - z)$ times `norm`, whose mean over $[0, 1]$ is `norm`;
- a tanh boundary layer, equal to `norm` at the wall and decaying to zero around $z = d$, with
  $\theta = 54\nu/U$ setting the width of the transition;
- a turbulent mean profile for bulk Reynolds number $Re_b$: with the friction Reynolds number
  estimated as $Re_\tau = 0.09\,Re_b^{0.88}$ and $z^+ = 2 Re_\tau z$ measured from the nearest
  wall, $u^+ = z^+$ for $z^+ \le 11.6$ and $u^+ = 2.5 \ln z^+ + 5.5$ above. It is rescaled to the
  bulk velocity afterwards.

```julia
couette(zc, n, norm) = [0.5*(1 - 2*zc[k+1])*norm for k in 1:n]
poiseuille(zc, n, norm) = [6*zc[k+1]*(1 - zc[k+1])*norm for k in 1:n]

function boundary_layer(zc, n, d, nu, norm)
    theta = 54*nu/norm
    [(0.5 + 0.5*ctanh((d/(2*theta))*(1 - zc[k+1]/d)))*norm for k in 1:n]
end

function log_profile(zc, n, reb)
    retau = Float64(0.09f0)*cpow(reb, 0.88f0)
    map(1:n) do k
        z = zc[k+1]*2*retau
        z >= retau && (z = 2*retau - z)
        z <= Float64(11.6f0) ? z : 2.5*clog(z) + 5.5
    end
end
```

## Velocity

The streamwise direction `ids` is $x$ unless the name ends in `-x`, `-y` or `-z` (e.g.
`poi-z`). The wall-normal direction `idn` and the transverse direction `idt` follow from it,
and `us`, `ut`, `un` are the arrays of the streamwise, transverse and normal components. The
profiles are evaluated at the cell centres along `idn` (`rn`) and `idt` (`rt`), on the
indices $0:n+1$.

The names `hcp`, `hcl` and `hdc` are half channels: the profile length is twice the domain
height, so the domain holds the lower half of the channel profile. With `poi` and `log` and
walls also along the transverse direction (duct), the profile is the product of the two 1D
profiles. The cases:

- `cou`: linear profile between the wall velocities `bcvel` (plane Couette);
- `poi`, `hcp`: Poiseuille with bulk velocity `velf` (if forced) or 1;
- `tbl`: tanh boundary layer of unit thickness, with noise;
- `iop`: Poiseuille of bulk velocity $\tfrac12|U_1 + U_2|$ (the wall velocities), shifted to zero
  mean;
- `zer`, `uni`: zero, uniform;
- `log`, `hcl`: turbulent mean profile with noise;
- `tgv`: 3D Taylor-Green vortex, $u = \sin x \cos y \cos z$, $v = -\cos x \sin y \cos z$, with
  coordinates scaled by $2\pi/l$;
- `tgv-2d-x|y|z`: 2D Taylor-Green vortex in the plane normal to the given direction, with its
  pressure $p = -\tfrac14(\cos 2x_a + \cos 2x_b)$; here the coordinates are not rescaled, so the
  period is $2\pi$;
- `ant`: the triperiodic flow of Antuono (2020), with $p = -\tfrac12|\mathbf u|^2$;
- `pdc`, `hdc`: Poiseuille driven by the pressure gradient `bforce`. In the laminar case the bulk
  velocity is $U_b = b\,h^2/(3\nu)$, $h$ the half height; with `is_wallturb`,
  $u_\tau = \sqrt{b h}$, $Re_\tau = u_\tau h/\nu$ and $U_b$ from the inverse of the
  $Re_\tau(Re_b)$ estimate above.

Each component is evaluated at its own face: $x$ at the faces for $u$ and at the centres for
$v$ and $w$, and so on. With `is_wallturb` the two cross-stream components are replaced by a
Taylor-Green pair of amplitude $U_b$ and the pressure is set to zero. Noise has amplitude 0.05, with a fixed seed per component; `is_mean`
rescales the streamwise component to the bulk velocity, with the volumes of its own faces.

```julia
function init_velocity!(u, v, w, p, prm, g)
    n, lo, dl, l, visc = g.n, g.lo, g.dl, prm.l, prm.visc
    rg = ntuple(d -> 1:n[d], 3)
    cbcvel, bcvel = prm.cbcvel, prm.bcvel
    U, V, W, P = (zeros(n .+ 2) for _ in 1:4)
    ini = prm.inivel
    ids = 1
    if length(ini) == 5 && ini[4] == '-' && ini[1:3] ∉ ("tgv", "ant") && ini[5] in "xyz"
        ids = findfirst(ini[5], "xyz"); ini = ini[1:3]
    end
    idt, idn = ids == 1 ? (2, 3) : ids == 2 ? (1, 3) : (2, 1)
    us, ut, un = ids == 1 ? (U, V, W) : ids == 2 ? (V, U, W) : (W, V, U)
    xc(d, i) = (i + lo[d] - 1 - 0.5)*dl[d]
    xf(d, i) = (i + lo[d] - 1 - 0.0)*dl[d]
    rn = idn == 3 ? g.zc[1:n[3]+2] : [xc(idn, i) for i in 0:n[idn]+1]
    rt = [xc(idt, j) for j in 0:n[idt]+1]
    u1d_t = ones(n[idt])
    lprof = ini in ("hcp", "hcl", "hdc") ? 2*l[idn] : l[idn]
    is_duct = ini in ("poi", "log") && cbcvel[1, idt, ids] == cbcvel[2, idt, ids] == 'D'
    is_noise = is_mean = false
    uref = 1.0
    ubulk = prm.is_forced[ids] ? prm.velf[ids] : uref
    nn = n[idn]
    if ini == "cou"
        u1d_n = couette(rn ./ lprof, nn, 1.0) .+ 0.5
        u1d_n = @. bcvel[1, idn, ids]*u1d_n + bcvel[2, idn, ids]*(1 - u1d_n)
        uref = abs(bcvel[2, idn, ids] - bcvel[1, idn, ids])
    elseif ini in ("poi", "hcp")
        u1d_n = poiseuille(rn ./ lprof, nn, ubulk)
        is_duct && (u1d_t = poiseuille(rt ./ l[idt], n[idt], 1.0))
        is_mean = true
    elseif ini == "tbl"
        u1d_n = boundary_layer(rn, nn, 1.0, visc, uref)
        is_noise = true
    elseif ini == "iop"
        ubulk = 0.5*abs(bcvel[1, idn, ids] + bcvel[2, idn, ids])
        u1d_n = poiseuille(rn ./ lprof, nn, ubulk)
        is_mean = true
    elseif ini == "zer"
        u1d_n = zeros(nn)
    elseif ini == "uni"
        u1d_n = fill(uref, nn)
    elseif ini in ("log", "hcl")
        u1d_n = log_profile(rn ./ lprof, nn, ubulk*lprof/visc)
        is_duct && (u1d_t = log_profile(rt ./ l[idt], n[idt], ubulk*l[idt]/visc))
        is_noise = is_mean = true
    elseif ini == "tgv"
        @foreach rg begin
            z = g.zc[k+1]/l[3]*2*pi
            yc = xc(2, j)/l[2]*2*pi; yf = xf(2, j)/l[2]*2*pi
            x_c = xc(1, i)/l[1]*2*pi; x_f = xf(1, i)/l[1]*2*pi
            U[i+1, j+1, k+1] =  csin(x_f)*ccos(yc)*ccos(z)*uref
            V[i+1, j+1, k+1] = -ccos(x_c)*csin(yf)*ccos(z)*uref
        end
    elseif ini in ("tgv-2d-x", "tgv-2d-y", "tgv-2d-z")
        ih = findfirst(ini[end], "xyz"); ia = mod(ih, 3) + 1; ib = mod(ih + 1, 3) + 1
        @foreach rg begin
            c = (xc(1, i), xc(2, j), g.zc[k+1]); f = (xf(1, i), xf(2, j), g.zf[k+1])
            vel = zeros(3)
            vel[ia] =  ccos(f[ia])*csin(c[ib])*uref
            vel[ib] = -csin(c[ia])*ccos(f[ib])*uref
            U[i+1, j+1, k+1], V[i+1, j+1, k+1], W[i+1, j+1, k+1] = vel
            P[i+1, j+1, k+1] = -(ccos(2*c[ia]) + ccos(2*c[ib]))/4*uref^2
        end
    elseif ini == "ant"                       # Antuono, JFM 890, A23 (2020)
        a = Float64(4f0*sqrt(2f0)/3f0/sqrt(3f0))
        sh = 0.5*pi
        @foreach rg begin
            zc_ = g.zc[k+1]/l[3]*2*pi + sh; zf_ = g.zf[k+1]/l[3]*2*pi + sh
            yc = xc(2, j)/l[2]*2*pi + sh; yf = xf(2, j)/l[2]*2*pi + sh
            x_c = xc(1, i)/l[1]*2*pi + sh; x_f = xf(1, i)/l[1]*2*pi + sh
            uu = a*(csin(x_f - 5*pi/6)*ccos(yc - 1*pi/6)*csin(zc_) - csin(x_f - 1*pi/6)*csin(yc)*ccos(zc_ - 5*pi/6))*uref
            vv = a*(csin(x_c)*csin(yf - 5*pi/6)*csin(zc_ - 1*pi/6) - ccos(x_c - 5*pi/6)*csin(yf - 1*pi/6)*csin(zc_))*uref
            ww = a*(ccos(x_c - 1*pi/6)*csin(yc)*csin(zf_ - 5*pi/6) - csin(x_c)*ccos(yc - 5*pi/6)*csin(zf_ - 1*pi/6))*uref
            U[i+1, j+1, k+1], V[i+1, j+1, k+1], W[i+1, j+1, k+1] = uu, vv, ww
            P[i+1, j+1, k+1] = -(uu^2 + vv^2 + ww^2)/2
        end
    elseif ini in ("pdc", "hdc")
        lref = lprof/2
        if prm.is_wallturb
            uref = cpow(prm.bforce[ids]*lref, 0.5f0)
            retau = uref*lref/visc
            reb = cpow(retau/Float64(0.09f0), 1f0/0.88f0)
            ubulk = reb*visc/(2*lref)
        else
            ubulk = prm.bforce[ids]*lref^2/(3*visc)
        end
        u1d_n = poiseuille(rn ./ lprof, nn, ubulk)
        is_mean = true
    else
        error("invalid name for the initial velocity field: '$(prm.inivel)'")
    end
    if !(ini[1:3] in ("tgv", "ant"))
        @foreach rg begin
            ii = (i, j, k)
            us[i+1, j+1, k+1] = u1d_t[ii[idt]]*u1d_n[ii[idn]]
        end
    end
    int(A) = view(A, 2:n[1]+1, 2:n[2]+1, 2:n[3]+1)
    if is_noise
        add_noise!(int(us), g.ng, lo, 123, 0.05)
        add_noise!(int(ut), g.ng, lo, 456, 0.05)
        add_noise!(int(un), g.ng, lo, 789, 0.05)
    end
    if is_mean
        dz = ids == 3 ? g.dzc : g.dzf
        set_mean!(int(us), dz ./ l[3] .* (dl[1]/l[1]) .* (dl[2]/l[2]), ubulk, g.comm)
        ini == "iop" && (int(us) .-= ubulk)
    end
    if prm.is_wallturb                        # Taylor-Green pair for the cross-stream components
        L = l[idn]
        dn = idn == 3 ? g.dzc[1:n[3]+2] : fill(dl[idn], n[idn] + 2)
        rfn = @. (rn/L + 0.5*dn/L)*2*pi
        rnn = @. rn/L*2*pi
        rs = ids == 3 ? g.zc[1:n[3]+2] : [xc(ids, i) for i in 0:n[ids]+1]
        rs = @. rs/l[ids]*2*pi
        rtt = @. rt/l[idt]*2*pi
        rft = [xf(idt, j) for j in 0:n[idt]+1] ./ l[idt] .* 2 .* pi
        @foreach rg begin
            ii = (i, j, k) .+ 1
            x = rs[ii[ids]]; yc = rtt[ii[idt]]; yf = rft[ii[idt]]; zc = rnn[ii[idn]]; zf = rfn[ii[idn]]
            ut[ii...] =  csin(x)*ccos(yf)*ccos(zc)*ubulk
            un[ii...] = -ccos(x)*csin(yc)*ccos(zf)*ubulk
            P[ii...] = 0.0
        end
    end
    copyto!(u, U); copyto!(v, V); copyto!(w, W); copyto!(p, P)
end
```

## Scalars

One-dimensional profiles along $z$. The reference value is the mean of the two $z$ boundary
values, or the target `scalf` of a forced scalar. `cou` is linear between the lower and upper
boundary values, `tbl` the tanh boundary layer with the diffusivity in place of $\nu$ (with
noise), `dhc` (differentially heated cavity) linear in $x$ between the two $x$ boundary values.

```julia
function init_scalar!(s, ini, bc, alpha, is_forced, scalf, g)
    n, lo, dl, l = g.n, g.lo, g.dl, g.l
    rg = ntuple(d -> 1:n[d], 3)
    S = zeros(n .+ 2)
    sref = 0.5*(bc[1, 3] + bc[2, 3])
    is_forced && (sref = scalf)
    zl = g.zc[1:n[3]+2]
    is_noise = false
    s1d = if ini == "zer" || ini == "dhc"
        zeros(n[3])
    elseif ini == "uni"
        fill(sref, n[3])
    elseif ini == "cou"
        q = couette(zl ./ l[3], n[3], 1.0) .+ 0.5
        @. bc[1, 3]*q + bc[2, 3]*(1 - q)
    elseif ini == "tbl"
        is_noise = true
        boundary_layer(zl, n[3], 1.0, alpha, 1.0)
    else
        error("invalid name for the initial scalar field: '$ini'")
    end
    @foreach rg begin
        S[i+1, j+1, k+1] = s1d[k]
    end
    if ini == "dhc"
        @foreach rg begin
            xx = (i + lo[1] - 1 - 0.5)*dl[1]/l[1]
            S[i+1, j+1, k+1] = (1 - xx)*bc[1, 1] + xx*bc[2, 1]
        end
    end
    is_noise && add_noise!(view(S, 2:n[1]+1, 2:n[2]+1, 2:n[3]+1), g.ng, lo, 123, 0.05)
    copyto!(s, S)
end
```


---
Source: [`src/initial.jl`](../../src/initial.jl)
