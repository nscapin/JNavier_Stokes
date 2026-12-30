# boundary conditions, one ghost layer; array index = grid index + 1

plane(A, idir, i) = selectdim(A, idir, i)

# Dirichlet: ghost = 2 r - mirror, boundary node = r; Neumann: ghost = mirror -/+ dr r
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

# mirror distances (bc_dist), ds indexed as ds(0:n+1)
function bc_dist(n, ibound, centered, ds)
    b = ibound*n + 1
    centered ? (ds[b], 0.0) : (ds[b], ds[b] + ds[b+1])
end

# boundary conditions of one field: type ('P', 'D', 'N') and value per side (lower, upper) and direction;
# stag = d: the field lives on the faces normal to d (staggered), stag = 0: cell centred
struct BC
    type::Matrix{Char}; value::Matrix{Float64}; stag::Int
end
BC(type, value) = BC(type, value, 0)

"""
    boundary!(g, A => bc, B => bc, ...; keep_norm = false, updt_norm = (true, true), lower = true, dirs = 1:3, halo = true)

Halo exchange of all the fields at once, then the boundary conditions of each field on the physical
boundaries. keep_norm (after a projection): the face-normal values of staggered fields keep the
corrected values, except at a lower Dirichlet/periodic boundary when updt_norm[1] (upper: updt_norm[2])
asks for them. lower = false: upper boundaries only.
"""
function boundary!(g, fields::Pair...; keep_norm = false, updt_norm = (true, true), lower = true, dirs = 1:3, halo = true)
    halo && update_halo!(first.(fields)...)
    for (A, b) in fields, idir in dirs, ib in 0:1
        g.is_bound[ib+1, idir] && (ib == 1 || lower) || continue
        t, r = b.type[ib+1, idir], b.value[ib+1, idir]
        if b.stag == idir
            pp = b.type[1, idir] == b.type[2, idir] == 'P'
            keep_norm && !(ib == 0 ? (pp || t == 'D') && updt_norm[1] : pp && updt_norm[2]) && continue
            set_bc!(A, t, ib, idir, false, r, g.drf[ib+1, idir])
        else
            set_bc!(A, t, ib, idir, true, r, g.drc[ib+1, idir])
        end
    end
end

# boundary values into the right-hand side, times norm
function add_bc_rhs!(p, s, g, norm = 1.0; dirs = 1:3)
    n = g.n
    for idir in dirs, ib in 0:1
        g.is_bound[ib+1, idir] || continue
        r = s.rhsb[ib+1, idir]*norm
        q = s.cf[idir] == 'f' && s.cbc[2, idir] != 'P' ? 1 : 0
        l = ib == 0 ? 2 : n[idir] - q + 1
        ri = ntuple(d -> d == idir ? (l:l) : (2:n[d]+1), 3)
        view(p, ri...) .+= r
    end
    p
end
