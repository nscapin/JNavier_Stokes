# Boundary conditions

Every field carries one ghost layer, so the array index is the grid index plus one. The boundary
conditions are imposed by filling the ghost layer (and, for a face field, the boundary face
itself) after the halo exchange between MPI tasks. Three types are supported per side and
direction: periodic `'P'`, Dirichlet `'D'` and Neumann `'N'`, the latter with a prescribed normal
derivative.

```julia
plane(A, idir, i) = selectdim(A, idir, i)
```

## Filling the ghost layer

For a cell-centred field (`centered`), the boundary lies halfway between the ghost cell and its
mirror, the first interior cell. Dirichlet sets the linear extrapolation that gives the value $r$
on the boundary, $A_g = 2r - A_m$; Neumann sets $A_g = A_m \mp \Delta\, r$, with $\Delta$ the
distance between the two centres and the sign given by the outward normal.

For a face field normal to the boundary, the lower boundary is the face of grid index 0 (array
index 1, the ghost layer itself) and the upper one is the face $n$ (array index $n + 1$). Dirichlet sets that face to $r$,
and at the upper side also the ghost face beyond it, by odd reflection about the boundary.
Neumann extrapolates from the last interior face with the slope $r$. The distances come in `dr`,
computed once by `ghost_distance`. Periodic directions are left to the halo exchange.

```julia
function set_bc!(A, ctype, ibound, idir, centered, r, dr)
    ctype == 'P' && return A          # periodicity comes with the halo exchange
    n = size(A, idir) - 2
    if centered
        ig, im = ibound == 0 ? (1, 2) : (n + 2, n + 1)
        if ctype == 'D'
            plane(A, idir, ig) .= 2r .- plane(A, idir, im)
        else
            plane(A, idir, ig) .= plane(A, idir, im) .+ (ibound == 0 ? -dr[1]*r : dr[1]*r)
        end
    elseif ibound == 0
        if ctype == 'D'
            plane(A, idir, 1) .= r
        else
            plane(A, idir, 1) .= plane(A, idir, 2) .- dr[1]*r
        end
    else
        if ctype == 'D'
            plane(A, idir, n + 1) .= r
            plane(A, idir, n + 2) .= 2r .- plane(A, idir, n)
        else
            plane(A, idir, n + 1) .= plane(A, idir, n) .+ dr[1]*r
            plane(A, idir, n + 2) .= plane(A, idir, n) .+ dr[2]*r
        end
    end
    A
end
```

The distances used by Neumann conditions, from the spacings `ds` of the local block indexed as
`ds(0:n+1)` (so `ds[b]` with `b = 1` is `ds(0)` and with `b = n + 1` is `ds(n)`). For a centred
field it is the spacing between the ghost and the mirror centre. For a face field the second
entry is the distance from the last interior face to the ghost face, two spacings away, used at
the upper side.

```julia
function ghost_distance(n, ibound, centered, ds)
    b = ibound*n + 1
    centered ? (ds[b], 0.0) : (ds[b], ds[b] + ds[b+1])
end
```

The conditions of one field: a type and a value per side (rows: lower, upper) and direction
(columns), and `stag = d` when the field lives on the faces normal to `d` (a velocity component),
`stag = 0` for a cell-centred field.

```julia
struct BC
    type::Matrix{Char}; value::Matrix{Float64}; stag::Int
end
BC(type, value) = BC(type, value, 0)
```

## Applying the conditions

A field is treated as a face field only along its own direction `b.stag`; along the other two
directions it is cell-centred. After a projection the normal velocity on the boundary faces
already holds the corrected value, which `keep_norm` preserves.

```julia
"""
    boundary!(g, A => bc, B => bc, ...; keep_norm = false, updt_norm = (true, true), lower = true, dirs = 1:3, halo = true)

Halo exchange of all the fields at once, then the boundary conditions of each field on the physical
boundaries. keep_norm (after a projection): the face-normal values of staggered fields keep the
corrected values, except at a lower Dirichlet/periodic boundary when updt_norm[1] (upper: updt_norm[2])
asks for them. lower = false: upper boundaries only.
"""
function boundary!(g, fields::Pair...; keep_norm = false, updt_norm = (true, true), lower = true, dirs = 1:3, halo = true)
    halo && update_halo!(first.(fields)...)
    for (A, b) in fields
        foreach_boundary(g; lower, dirs) do d, side
            t, r = b.type[side, d], b.value[side, d]
            if b.stag == d
                per = b.type[1, d] == b.type[2, d] == 'P'
                keep_norm && !(side == 1 ? (per || t == 'D') && updt_norm[1] : per && updt_norm[2]) && return
                set_bc!(A, t, side - 1, d, false, r, g.drf[side, d])
            else
                set_bc!(A, t, side - 1, d, true, r, g.drc[side, d])
            end
        end
    end
end
```

## Boundary terms of the elliptic solvers

The Poisson and Helmholtz solvers work on the interior unknowns only. The known boundary values
enter the first and last planes of the right-hand side as the constant `s.rhsb[side, d]` (see
`boundary_rhs` in `poisson.jl`), here multiplied by `norm`. For a face field along `d` with a
non-periodic upper boundary the boundary face is not an unknown (`q = 1`), so the upper term goes
into the plane of the last interior face.

```julia
function add_bc_rhs!(p, s, g, norm = 1.0; dirs = 1:3)
    n = g.n
    foreach_boundary(g; dirs) do d, side
        q = s.cf[d] == 'f' && s.cbc[2, d] != 'P' ? 1 : 0
        l = side == 1 ? 2 : n[d] - q + 1
        view(p, ntuple(c -> c == d ? (l:l) : (2:n[c]+1), 3)...) .+= s.rhsb[side, d]*norm
    end
    p
end
```


---
Source: [`src/bc.jl`](../../src/bc.jl)
