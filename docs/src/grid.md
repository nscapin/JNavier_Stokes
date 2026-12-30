# Grid and domain decomposition

The domain $[0, l_x] \times [0, l_y] \times [0, l_z]$ is covered by $n_x \times n_y \times n_z$
cells. The spacing is uniform in $x$ and $y$, $\Delta x = l_x/n_x$, $\Delta y = l_y/n_y$, and may
be stretched in $z$. On the staggered grid a cell $k$ spans $[z^f_{k-1}, z^f_k]$, has width
$\Delta z^f_k = z^f_k - z^f_{k-1}$ and centre $z^c_k$; $\Delta z^c_k = z^c_{k+1} - z^c_k$ is the
distance between two centres, i.e. the width of the control volume of $w$ on the face $k$.

All arrays carry one ghost layer on each side: the grid indices $0, \dots, n+1$ are stored at
the array indices $1, \dots, n+2$, so the grid point $k$ sits at `z[k+1]` (the offset `o` below).

The domain is split among the MPI tasks in pencils: the direction `pencil` is not split,
the other two are split over a 2D processor grid. This file builds the $z$ grid, chooses the
processor grid, assembles the `Grid` struct with the global and local metric arrays, and writes
the grid files.

```julia
# glibc tanh: Julia's own differs by 1 ulp at some points
ctanh(x::Float64) = ccall((:tanh, "libm.so.6"), Float64, (Float64,), x)
```

## Stretching functions

`stretched_point` maps a uniform coordinate $z_0 = k/n \in [0, 1]$ to the stretched face
position, with stretching factor $a$ (`stretch = (kind, a)` in the setup; $a \le \epsilon$ means
uniform). All variants are hyperbolic tangents:

- `:walls`: $z = \tfrac12\left(1 + \tanh((z_0 - \tfrac12)a)/\tanh(a/2)\right)$, fine at both walls;
- `:bottom`: $z = 1 + \tanh((z_0 - 1)a)/\tanh a$, fine at the lower wall $z = 0$;
- `:top`: the mirror image of `:bottom`, fine at the upper wall $z = 1$;
- `:centre`: two half tanh profiles, fine at the centre $z = \tfrac12$ and coarse at the walls.

```julia
function stretched_point(kind, a, z0)
    a > eps() || return z0
    kind === :bottom && return 1.0*(1 + ctanh((z0 - 1)*a)/ctanh(a))
    kind === :top && return 1 - (1 + ctanh((1 - z0 - 1)*a)/ctanh(a))
    if kind === :centre
        return z0 <= 0.5 ? 0.5*(1 - 1 + ctanh(2a*(z0 - 0))/ctanh(a)) :
                           0.5*(1 + 1 + ctanh(2a*(z0 - 1))/ctanh(a))
    end
    0.5*(1 + ctanh((z0 - 0.5)*a)/ctanh(a/2))
end
```

`:natural`: the channel grid of Pirozzoli & Orlandi, JCP 439 (2021), clustered at both walls. With
$k$ the distance in cells from the nearest wall,
$$ z(k) \propto \frac{1}{1 + (k/k_b)^2}\left(\Delta y^+ k + \left(\tfrac34 \alpha c_\eta k\right)^{4/3} (k/k_b)^2\right), $$
which gives a uniform wall spacing $\Delta y^+$ near the wall and a spacing proportional to the
Kolmogorov scale further out. The profile is normalised by its value at the centre
($k = n_z/2$, the `retau` below), so that $z(n_z/2) = 1/2$, and mirrored for the upper half.

```julia
function stretched_point_natural(kg, nzg; kb = 32.0, alpha = pi/1.5, c_eta = 0.8, dyp = 0.05)
    n = nzg/2
    retau = 1/(1 + (n/kb)^2)*(dyp*n + (3/4*alpha*c_eta*n)^(4/3)*(n/kb)^2)
    k = 1.0*min(kg, nzg - kg)
    z = 1/(1 + (k/kb)^2)*(dyp*k + (3/4*alpha*c_eta*k)^(4/3)*(k/kb)^2)/(2*retau)
    kg > nzg - kg ? 1 - z : z
end
```

## Spacings and coordinates along z

`grid_spacing` returns $\Delta z^c$, $\Delta z^f$, $z^c$, $z^f$ on the grid indices $0:n+1$.
The faces $z^f_k$, $k = 1, \dots, n$, come from the stretching function and give
$\Delta z^f_k$; the ghost widths copy the opposite end (periodic) or the adjacent cell
(walls). Then
$$ \Delta z^c_k = \tfrac12(\Delta z^f_k + \Delta z^f_{k+1}), $$
and the coordinates are rebuilt from the widths starting at $z^f_0 = 0$, so that the ghost
points are consistent with the ghost widths. In the uniform case all widths are $l_z/n$.

```julia
function grid_spacing(kind, n, a, lz, is_periodic)
    o = 1                                   # z(k) -> z[k+o]
    natural = kind === :natural
    zf = zeros(n + 2); zc = zeros(n + 2); dzf = zeros(n + 2); dzc = zeros(n + 2)
    for k in 1:n
        zf[k+o] = (natural ? stretched_point_natural(k, n) : stretched_point(kind, a, k/n))*lz
    end
    if abs(a) < eps() && !natural
        dzf .= lz/n; dzc .= lz/n
    else
        for k in 1:n
            dzf[k+o] = zf[k+o] - zf[k-1+o]
        end
        dzf[0+o]   = is_periodic ? dzf[n+o] : dzf[1+o]
        dzf[n+1+o] = is_periodic ? dzf[1+o] : dzf[n+o]
        for k in 0:n
            dzc[k+o] = 0.5*(dzf[k+o] + dzf[k+1+o])
        end
        dzc[n+1+o] = is_periodic ? dzc[1+o] : dzc[n+o]
    end
    zc[0+o] = -dzf[0+o]/2; zf[0+o] = 0.0
    for k in 1:n+1
        zc[k+o] = zf[k-1+o] + 0.5*dzf[k+o]
        zf[k+o] = zf[k-1+o] + dzf[k+o]
    end
    dzc, dzf, zc, zf
end
```

## The grid struct

`ng` is the global size, `n` the local one, `lo:hi` the global indices of the local cells.
`dl` and `hl = 1/dl` are the uniform spacings and their inverses (the $z$ entry is the mean
spacing $l_z/n_z$; the stretched metric is in the $z$ arrays). The $z$ metric is stored twice: the
local slices (`dzc`, ..., indices $0:n+1$ of this task) and the global arrays (`*_glob`,
$0:n_z+1$), which the Poisson and Helmholtz solvers and the output need. `hzc`, `hzf`, `wzm`,
`wzp` are copies on the compute device (CPU or GPU array type) for the kernels. `vol_c` and
`vol_f` are the cell volumes divided by the domain volume, for $w$ (width $\Delta z^c$) and
for the other fields (width $\Delta z^f$). `edge[ib, d]` tells whether this task touches the
lower (`ib = 1`) or upper (`ib = 2`) boundary in direction `d`; `drc`, `drf` are the distances
used to mirror cell-centred and face values across that boundary (see `ghost_distance`).

```julia
struct Grid{V}
    ng::NTuple{3,Int}; n::NTuple{3,Int}; lo::NTuple{3,Int}; hi::NTuple{3,Int}
    l::NTuple{3,Float64}; dl::NTuple{3,Float64}; hl::NTuple{3,Float64}
    pencil_dir::Int; dims::NTuple{2,Int}; periodic::NTuple{3,Bool}
    dzc::Vector{Float64}; dzf::Vector{Float64}; zc::Vector{Float64}; zf::Vector{Float64}   # local, 0:n+1
    dzc_glob::Vector{Float64}; dzf_glob::Vector{Float64}; zc_glob::Vector{Float64}; zf_glob::Vector{Float64}
    hzc_glob::Vector{Float64}; hzf_glob::Vector{Float64}
    xc_glob::Vector{Float64}; xf_glob::Vector{Float64}; yc_glob::Vector{Float64}; yf_glob::Vector{Float64}
    hzc::V; hzf::V; wzm::V; wzp::V                      # device copies for the kernels
    vol_c::Vector{Float64}; vol_f::Vector{Float64}
    edge::Matrix{Bool}
    drc::Matrix{NTuple{2,Float64}}; drf::Matrix{NTuple{2,Float64}}
    bc_vel::NTuple{3,BC}; bc_p::BC                          # boundary conditions of u, v, w and p
    comm::MPI.Comm; topo::Any                               # topo: 2D topology of the pencils
end
```

## Processor grid

`dims` are the numbers of tasks along the two decomposed directions `ipt`. With
`ranks = (0, 0)` in the setup the grid is chosen here: among the factorisations
$n_p = a\,b$ with $a$ dividing `ng[ipt[1]]` and $b$ dividing `ng[ipt[2]]`, the one with the
smallest $|a - b|$, ties going to $a < b$. A grid with a single point in some direction is
a 2D case, and the tasks are all put along one of the other directions.

```julia
function choose_dims(dims, ng, ipt, np)
    if all(dims .== 0)
        any(ng .== 1) && return ng[1] == 1 ? (1, np) : ng[3] == 1 ? (np, 1) : (1, 1)
        cands = [(a, np ÷ a) for a in 1:np if np % a == 0 && ng[ipt[1]] % a == 0 && ng[ipt[2]] % (np ÷ a) == 0]
        isempty(cands) && error("no processor grid of $np tasks divides ng = $ng")
        return cands[argmin([abs(a - b) + 0.5*(a > b) for (a, b) in cands])]
    end
    dims
end
```

## Construction

`pd` is the number of tasks per direction (1 along the pencil axis). The global grid of the
halo library is created with local sizes $n + 2$, i.e. one ghost layer per side, and with the
periodicity taken from the pressure boundary conditions. The global $z$ arrays are computed on
every task and sliced with the global indices `lo[3]:lo[3]+n[3]+1` (local $0:n+1$).

The weights `wzm[k]` $= h^c_k/h^f_k$ and `wzp[k]` $= h^c_k/h^f_{k+1}$ (with $h = 1/\Delta z$)
weigh the two cells adjacent to a $z$ face when a cell quantity is averaged onto it; `wzp` of
the last ghost point has no upper neighbour and is set to 0. `xg` gives the global $x$ or $y$
coordinates of the centres (shift 0.5) or faces (shift 0) on the indices $0:n_g+1$. `topo`
is the 2D Cartesian sub-communicator of the decomposed directions, used for the pencil
transposes of the Poisson and Helmholtz solvers.

```julia
function Grid(prm, comm = MPI.COMM_WORLD)
    ng = prm.n
    ipa = prm.pencil
    ipt = Tuple(d for d in 1:3 if d != ipa)
    np = MPI.Comm_size(comm)
    dims = choose_dims(prm.ranks, ng, ipt, np)
    prod(dims) == np || error("dims = $dims does not match $np MPI tasks")
    pd = ntuple(d -> d == ipa ? 1 : dims[findfirst(==(d), ipt)], 3)
    n = ng .÷ pd
    n .* pd == ng || error("ng = $ng must be divisible by the processor grid $pd")
    per = ntuple(d -> prm.pbc[1, d] == prm.pbc[2, d] == 'P', 3)
    _, _, _, coords, comm = init_global_grid(n[1] + 2, n[2] + 2, n[3] + 2; dimx = pd[1], dimy = pd[2], dimz = pd[3],
                                             periodx = per[1], periody = per[2], periodz = per[3],
                                             reorder = 0, quiet = true, init_MPI = !MPI.Initialized(), comm = comm)
    lo = Tuple(coords .* n .+ 1); hi = lo .+ n .- 1
    l = prm.L
    dl = l ./ ng; hl = dl .^ (-1)
    dzc_glob, dzf_glob, zc_glob, zf_glob = grid_spacing(prm.stretch, ng[3], prm.stretch_factor, l[3], per[3])
    kk = lo[3]:lo[3]+n[3]+1                                 # local 0:n+1 in the global 0:ng+1 arrays
    dzc, dzf, zc, zf = dzc_glob[kk], dzf_glob[kk], zc_glob[kk], zf_glob[kk]
    hzc = dzc .^ (-1); hzf = dzf .^ (-1)
    wzm = hzc ./ hzf; wzp = [k < n[3] + 2 ? hzc[k]/hzf[k+1] : 0.0 for k in eachindex(hzc)]
    vol_c = @. dl[1]*dl[2]*dzc/(l[1]*l[2]*l[3]); vol_f = @. dl[1]*dl[2]*dzf/(l[1]*l[2]*l[3])
    xg(d, s) = [(k - s)*dl[d] for k in 0:ng[d]+1]
    edge = [coords[d] == (ib == 1 ? 0 : pd[d] - 1) for ib in 1:2, d in 1:3]
    ds = (fill(dl[1], n[1] + 2), fill(dl[2], n[2] + 2))
    drc = [ghost_distance(n[d], ib - 1, true,  d < 3 ? ds[d] : dzc) for ib in 1:2, d in 1:3]
    drf = [ghost_distance(n[d], ib - 1, false, d < 3 ? ds[d] : dzf) for ib in 1:2, d in 1:3]
    topo = MPITopology{2}(MPI.Cart_sub(comm, [d != ipa for d in 1:3]))
    dev(x) = Data.Array(x)
    Grid(ng, n, lo, hi, l, dl, hl, ipa, dims, per, dzc, dzf, zc, zf,
         dzc_glob, dzf_glob, zc_glob, zf_glob, dzc_glob .^ (-1), dzf_glob .^ (-1), xg(1, 0.5), xg(1, 0.0), xg(2, 0.5), xg(2, 0.0),
         dev(hzc), dev(hzf), dev(wzm), dev(wzp), vol_c, vol_f, edge, drc, drf,
         ntuple(c -> BC(prm.ubc[:, :, c], prm.ubc_val[:, :, c], c), 3), BC(prm.pbc, prm.pbc_val), comm, topo)
end
```

## Grid files

Written once by the master task: `geometry.out` (global size and domain lengths),
`grid.bin` (raw `Float64` arrays $\Delta z^c$, $\Delta z^f$, $z^c$, $z^f$ on the interior
indices $1:n_z$, one after the other) and `grid.out` (one text row per index $0:n_z+1$:
a zero column, then $z^f$, $z^c$, $\Delta z^f$, $\Delta z^c$).

```julia
function save_grid(g, datadir)
    ng = g.ng
    open(joinpath(datadir, "geometry.out"), "w") do io
        println(io, " ", join(ng, " "))
        println(io, join((" " * fes(x) for x in g.l)))
    end
    r = 2:ng[3]+1
    open(io -> write(io, g.dzc_glob[r], g.dzf_glob[r], g.zc_glob[r], g.zf_glob[r]), joinpath(datadir, "grid.bin"), "w")
    open(joinpath(datadir, "grid.out"), "w") do io
        for k in 1:ng[3]+2
            println(io, join((" " * fes(x) for x in (0.0, g.zf_glob[k], g.zc_glob[k], g.dzf_glob[k], g.dzc_glob[k]))))
        end
    end
end
```


---
Source: [`src/grid.jl`](../../src/grid.jl)
