# Utilities

Global reductions (bulk mean, divergence norms), the time-step limit and the number formats
of the text output. Reductions run serially in a fixed order inside each task
(`@foreach reduction`), then over the tasks with `MPI.Allreduce`, so the results do not depend
on the number of threads.

```julia
# interior cells of the local arrays (array indices 2:n+1, grid indices 1:n)
interior(g) = ntuple(d -> 2:g.n[d]+1, 3)
```

## Reductions

Volume average $\langle A \rangle = \sum_{ijk} A_{ijk}\, V_k$, where `r` holds the cell volumes
divided by the domain volume along $z$ (`vol_f` for cell centres and $u$, $v$, `vol_c` for $w$),
indexed with the array index `k`.

```julia
function bulk_mean(A, r, g)
    s = 0.0
    @foreach reduction(+:s) interior(g) s += A[I]*r[k]
    MPI.Allreduce(s, +, g.comm)
end
```

Smallest grid spacing entering the viscous time-step limit. With implicit diffusion along $z$
only (`oned`), the $z$ spacing does not restrict the time step and is left out.

```julia
function min_spacing(g, oned)
    d = min(g.dl[1], g.dl[2])
    oned || (d = min(d, minimum(1 ./ Array(g.hzf))))
    MPI.Allreduce(d, min, g.comm)
end
```

## Time-step limit

The convective limit needs $\sum_d |u_d|/\Delta x_d$ at every velocity point. On the face of
component $c$, $|u_c|$ is available; the other components are averaged from the four
surrounding faces before taking the absolute value.

```julia
Base.@propagate_inbounds function face_speed(u, I, c, d)
    c == d && return abs(u[c][I])
    ec, ed, ud = unit[c], unit[d], u[d]
    0.25*abs(ud[I] + ud[I-ed] + ud[I+ec] + ud[I+ec-ed])
end
```

$\sum_d |u_d|/\Delta x_d$ at the face of component $c$; along $z$ the spacing at a $w$ face is
$\Delta z^c$, at the other faces $\Delta z^f$.

```julia
Base.@propagate_inbounds courant(u, m, I, c) =
    face_speed(u, I, c, 1)*hf(m, 1, I) + face_speed(u, I, c, 2)*hf(m, 2, I) +
    face_speed(u, I, c, 3)*(c == 3 ? hc(m, 3, I) : hf(m, 3, I))
```

Largest stable time step of the three-stage Runge-Kutta scheme,
$$ \Delta t_\text{max} = \min\left( \frac{\sqrt 3}{\max \sum_d |u_d|/\Delta x_d},\;
   \frac{1.65}{12} \frac{\Delta x_\text{min}^2}{\max(\nu, \alpha)} \right), $$
where $\sqrt 3$ bounds the scheme on the imaginary axis (advection) and $12/\Delta x^2$ is the
largest eigenvalue of the 3D discrete Laplacian with spacing $\Delta x$; `alpha` is the largest
scalar diffusivity. With implicit diffusion in all directions (`imp3d`) only the convective
limit applies. The constants are evaluated in single precision and then widened, on purpose,
for reproducible time steps. A fluid at rest gives `dti = 1`.

```julia
function dt_max(g, visc, alpha, dxmin, u; imp3d = false)
    m = Metric(g)
    dti = 0.0
    @foreach reduction(max:dti) interior(g) begin
        @foreach_dimension dti = max(dti, courant(u, m, I, dim_x))
    end
    dti = MPI.Allreduce(dti, max, g.comm)
    dti < eps() && (dti = 1.0)
    imp3d && return Float64(sqrt(3f0))/dti
    min(Float64(1.65f0/12f0)/max(visc, alpha)*dxmin^2, Float64(sqrt(3f0))/dti)
end
```

Mean and maximum of the discrete divergence over the cells, a check of the projection. The
mean is the volume integral divided by the domain volume, so it measures the net flux through
the boundaries.

```julia
function divergence_norms(g, u)
    m = Metric(g)
    dmax = 0.0; dtot = 0.0
    @foreach reduction(max:dmax) reduction(+:dtot) interior(g) begin
        d = divergence(u, m, I)
        dmax = max(dmax, abs(d)); dtot += d*g.dl[1]*g.dl[2]/hf(m, dim_z, I)
    end
    MPI.Allreduce(dtot, +, g.comm)/prod(g.l), MPI.Allreduce(dmax, max, g.comm)
end
```

## Number formats

Fixed-width scientific formats for the text output, both with a three-digit exponent.
`fes` gives 24 characters, `d.dddddddddddddddd` with 16 decimals (e.g. `1.0000000000000000E+000`).
`fe16` gives 16 characters with the mantissa written as `0.ddddddd` (7 significant digits),
so the exponent is one larger than in the usual normalisation; zero keeps its sign.

```julia
function fes(x::Float64)
    isfinite(x) || return lpad(string(x), 24)
    m, e = split(@sprintf("%.16e", x), 'e')
    ei = parse(Int, e)
    lpad(m * "E" * (ei < 0 ? "-" : "+") * lpad(abs(ei), 3, '0'), 24)
end

function fe16(x::Float64)
    isfinite(x) || return lpad(string(x), 16)
    x == 0 && return lpad((signbit(x) ? "-" : "") * "0.0000000E+000", 16)
    m, e = split(@sprintf("%.6e", x), 'e')
    neg = m[1] == '-'
    digs = replace(lstrip(m, '-'), "." => "")
    ei = parse(Int, e) + 1
    lpad((neg ? "-" : "") * "0." * digs * "E" * (ei < 0 ? "-" : "+") * lpad(abs(ei), 3, '0'), 16)
end
```


---
Source: [`src/utils.jl`](../../src/utils.jl)
