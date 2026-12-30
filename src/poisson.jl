# FFT-based Poisson/Helmholtz solver: r2r/c2c transforms in x, y, tridiagonal solve in z
# cf[d] = 'c' (cell-centred) or 'f' (face-centred, the normal velocity component along d)

function eigenvalues(n, bc, cf)
    s = bc[1]*bc[2]
    lam = zeros(n)
    if s == "PP"
        for l in 1:n; lam[l] = -2*(1 - cos((2*(l - 1))*pi/(1.0*n))); end
    elseif cf == 'c'
        for l in 1:n
            lam[l] = s == "NN" ? -2*(1 - cos((l - 1)*pi/(1.0*n))) :
                     s == "DD" ? -2*(1 - cos(l*pi/(1.0*n))) :
                                 -2*(1 - cos((2*l - 1)*pi/(2.0*n)))
        end
    else                                    # point n is a boundary or a dependent value
        for l in 1:n-1
            lam[l] = s == "NN" ? -2*(1 - cos((l - 1)*pi/(1.0*(n - 1)))) :
                     s == "DD" ? -2*(1 - cos(l*pi/(1.0*(n + 1 - 1)))) :
                                 -2*(1 - cos((2*l - 1)*pi/(2.0*n - 1.0)))
        end
    end
    lam
end

# r2r kinds, round-trip factor and number of excluded end points (find_fft)
function fft_kinds(bc, cf)
    s = bc[1]*bc[2]
    s == "PP" && return FFTW.R2HC, FFTW.HC2R, 1.0, 0.0, 0
    if cf == 'c'
        s == "NN" && return FFTW.REDFT10, FFTW.REDFT01, 2.0, 0.0, 0
        s == "DD" && return FFTW.RODFT10, FFTW.RODFT01, 2.0, 0.0, 0
        s == "ND" && return FFTW.REDFT11, FFTW.REDFT11, 2.0, 0.0, 0
        return FFTW.RODFT11, FFTW.RODFT11, 2.0, 0.0, 0
    end
    s == "NN" && return FFTW.REDFT10, FFTW.REDFT01, 2.0, 0.0, 1
    s == "DD" && return FFTW.RODFT00, FFTW.RODFT00, 2.0, 1.0, 1
    return FFTW.REDFT10, FFTW.REDFT01, 2.0, -0.5, 0          # ND, DN: DCT-VIII via a 2n-1 DCT
end

# tridiagonal coefficients along z; dzci, dzfi global, 0:n+1 -> 1:n+2
function tridiag(bc, n, dzci, dzfi, cf)
    a = zeros(n); b = zeros(n); c = zeros(n)
    n == 1 && bc[1] == bc[2] == 'P' && return a, b, c
    for k in 1:n
        if cf == 'c'
            a[k] = dzfi[k+1]*dzci[k]; c[k] = dzfi[k+1]*dzci[k+1]
        else
            a[k] = dzfi[k+1]*dzci[k+1]; c[k] = dzfi[k+2]*dzci[k+1]
        end
    end
    @. b = -(a + c)
    f(t) = t == 'P' ? 0.0 : t == 'D' ? -1.0 : 1.0
    if cf == 'c'
        b[1] = b[1] + f(bc[1])*a[1]
        b[n] = b[n] + f(bc[2])*c[n]
    else
        bc[1] == 'N' && (b[1] = b[1] + f(bc[1])*a[1])
        bc[2] == 'N' && (b[n-1] = b[n-1] + f(bc[2])*c[n-1])
    end
    a, b, c
end

# constant boundary contribution to the right-hand side (bc_rhs)
function bc_rhs(cbc, bc, dlc, dlf, cf)
    r = zeros(2)
    for ib in 1:2
        sgn = ib == 1 ? 1.0 : -1.0
        factor = cbc[ib] == 'P' ? 0.0 :
                 cbc[ib] == 'D' ? (cf == 'c' ? -2*bc[ib] : -bc[ib]) :
                                  sgn*(cf == 'c' ? dlc[ib] : dlf[ib])*bc[ib]
        r[ib] = factor/dlc[ib]/dlf[ib]
    end
    r
end

# pencil buffers shared by all solvers; ipencil: orientation of the fields (1: x-, 2: y-, 3: z-pencils)
struct PencilWork{PX,PY,PZ}
    px::PX; py::PY; pz::PZ
    ipencil::Int
    d::Array{Float64,3}; p2::Array{Float64,3}       # z-pencil shape
    dx::Array{Float64,3}; p2x::Array{Float64,3}     # field shape, for z solves without transposes
end

function PencilWork(topo, ng, ipencil = 1)
    pen_x = Pencil(topo, ng, (2, 3))
    pen_y = Pencil(pen_x; decomp_dims = (1, 3))
    pen_z = Pencil(pen_x; decomp_dims = (1, 2))
    px, py, pz = (PencilArray{Float64}(undef, q) for q in (pen_x, pen_y, pen_z))
    pin = (px, py, pz)[ipencil]
    PencilWork(px, py, pz, ipencil, zeros(size(parent(pz))), zeros(size(parent(pz))),
               zeros(size(parent(pin))), zeros(size(parent(pin))))
end

# field interior <-> x-pencils (z -> y -> x)
function to_x!(w, p)
    pin = (w.px, w.py, w.pz)[w.ipencil]
    nx, ny, nz = size(parent(pin))
    parent(pin) .= view(p, 2:nx+1, 2:ny+1, 2:nz+1)
    w.ipencil == 3 && transpose!(w.py, w.pz)
    w.ipencil >= 2 && transpose!(w.px, w.py)
end

function from_x!(p, w)
    w.ipencil >= 2 && transpose!(w.py, w.px)
    w.ipencil == 3 && transpose!(w.pz, w.py)
    pin = (w.px, w.py, w.pz)[w.ipencil]
    nx, ny, nz = size(parent(pin))
    view(p, 2:nx+1, 2:ny+1, 2:nz+1) .= parent(pin)
end

# one transformed direction: plans on the full array, on the first n-1 points, or on a 2n-1 work array
struct Axis{A,P}
    arr::A; fwd::P; bwd::P
    mixed::Bool; rev::Bool; nnface::Bool
end

function Axis(a, dim, bc, cf)
    kf, kb, _, _, iexcl = fft_kinds(bc, cf)
    mixed = cf == 'f' && bc[1] != bc[2]
    n = size(a, dim)
    arr = if mixed
        sz = collect(size(a)); sz[dim] = 2n - 1; zeros(sz...)
    elseif iexcl == 1
        dim == 1 ? view(a, 1:n-1, :, :) : view(a, :, 1:n-1, :)
    else
        a
    end
    Axis(arr, FFTW.plan_r2r!(arr, kf, dim; flags = FFTW.ESTIMATE),
         FFTW.plan_r2r!(arr, kb, dim; flags = FFTW.ESTIMATE),
         mixed, bc[1]*bc[2] == "DN", cf == 'f' && bc[1]*bc[2] == "NN")
end

struct Solver{W,AX,AY}
    w::W; ax::AX; ay::AY
    lambdaxy::Matrix{Float64}
    a::Vector{Float64}; b::Vector{Float64}; c::Vector{Float64}
    norm::Float64
    rhsb::Matrix{Float64}              # (side, dir), added at the boundary planes
    cbc::Matrix{Char}; cf::NTuple{3,Char}
    q::Int; periodic_z::Bool; singular::Bool
end

function Solver(w::PencilWork, ng, dli, dzci_g, dzfi_g, cbc, bc, cf; singular = false)
    px, py = parent(w.px), parent(w.py)
    ax = Axis(px, 1, cbc[:, 1], cf[1])
    ay = Axis(py, 2, cbc[:, 2], cf[2])
    norm = 1.0
    for d in 1:2
        _, _, n1, n2, iexcl = fft_kinds(cbc[:, d], cf[d])
        norm = norm*n1*(ng[d] + n2 - iexcl)
    end
    norm = norm^(-1)
    lx = eigenvalues(ng[1], cbc[:, 1], cf[1])*dli[1]^2
    ly = eigenvalues(ng[2], cbc[:, 2], cf[2])*dli[2]^2
    rx, ry = range_local(pencil(w.pz))[1:2]
    lambdaxy = [lx[i] + ly[j] for i in rx, j in ry]
    a, b, c = tridiag(cbc[:, 3], ng[3], dzci_g, dzfi_g, cf[3])
    dl = dli .^ (-1); dzc = dzci_g .^ (-1); dzf = dzfi_g .^ (-1)
    n3 = ng[3]
    dlc3 = cf[3] == 'c' ? (dzc[1], dzc[n3+1]) : (dzc[2], dzc[n3])
    rhsb = hcat(bc_rhs(cbc[:, 1], bc[:, 1], (dl[1], dl[1]), (dl[1], dl[1]), cf[1]),
                bc_rhs(cbc[:, 2], bc[:, 2], (dl[2], dl[2]), (dl[2], dl[2]), cf[2]),
                bc_rhs(cbc[:, 3], bc[:, 3], dlc3, (dzf[2], dzf[n3+1]), cf[3]))
    q = cf[3] == 'f' && cbc[2, 3] != 'P' ? 1 : 0
    Solver(w, ax, ay, lambdaxy, a, b, c, norm, rhsb, Matrix(cbc), cf, q, cbc[1, 3] == cbc[2, 3] == 'P', singular)
end

# DCT-VIII through a DCT of length 2m+1 (prep_dctviii/posp_dctviii); dim 1 or 2
function fft_pre!(w, a, dim, fwd, rev)
    m = size(a, dim) - 1; nf = 2m + 1
    fill!(w, 0.0)
    if dim == 1
        @inbounds for k in axes(a, 3), j in axes(a, 2), i in 1:m
            if fwd
                ii = rev ? m - i + 1 : i
                w[i, j, k] = a[ii, j, k]; w[nf-i+1, j, k] = -a[ii, j, k]
            else
                w[2i, j, k] = a[i, j, k]
            end
        end
    else
        @inbounds for k in axes(a, 3), j in 1:m, i in axes(a, 1)
            if fwd
                jj = rev ? m - j + 1 : j
                w[i, j, k] = a[i, jj, k]; w[i, nf-j+1, k] = -a[i, jj, k]
            else
                w[i, 2j, k] = a[i, j, k]
            end
        end
    end
end

function fft_post!(a, w, dim, fwd, rev)
    m = size(a, dim) - 1
    if dim == 1
        @inbounds for k in axes(a, 3), j in axes(a, 2)
            for i in 1:m
                fwd ? (a[i, j, k] = 0.5*w[2i, j, k]) : (a[rev ? m - i + 1 : i, j, k] = w[i, j, k])
            end
            a[m+1, j, k] = 0.0
            !fwd && rev && (a[m+1, j, k] = a[m, j, k])
        end
    else
        @inbounds for k in axes(a, 3)
            for j in 1:m, i in axes(a, 1)
                fwd ? (a[i, j, k] = 0.5*w[i, 2j, k]) : (a[i, rev ? m - j + 1 : j, k] = w[i, j, k])
            end
            for i in axes(a, 1)
                a[i, m+1, k] = 0.0
                !fwd && rev && (a[i, m+1, k] = a[i, m, k])
            end
        end
    end
end

function transform!(ax::Axis, a, dim, fwd)
    if ax.mixed
        fft_pre!(ax.arr, a, dim, fwd, ax.rev)
        (fwd ? ax.fwd : ax.bwd) * ax.arr
        fft_post!(a, ax.arr, dim, fwd, ax.rev)
    else
        (fwd ? ax.fwd : ax.bwd) * ax.arr
    end
    if !fwd && ax.nnface
        n = size(a, dim)
        dim == 1 ? (a[n, :, :] .= view(a, n - 1, :, :)) : (a[:, n, :] .= view(a, :, n - 1, :))
    end
end

# solve lap(p) + shift = rhs in place, p with one ghost layer; b and norm overridable for Helmholtz
function solve!(s::Solver, p; b = s.b, norm = s.norm)
    w = s.w
    px, py, pz = parent(w.px), parent(w.py), parent(w.pz)
    to_x!(w, p)
    transform!(s.ax, px, 1, true)
    transpose!(w.py, w.px)
    transform!(s.ay, py, 2, true)
    transpose!(w.pz, w.py)
    thomas!(pz, size(pz, 3) - s.q, s.a, b, s.c, s.lambdaxy, norm, w.d, w.p2, s.periodic_z, s.singular)
    transpose!(w.py, w.pz)
    transform!(s.ay, py, 2, false)
    transpose!(w.px, w.py)
    transform!(s.ax, px, 1, false)
    from_x!(p, w)
    p
end

# tridiagonal solves along z only, for the 1D implicit diffusion
function solve_z!(s::Solver, p; b = s.b, norm = 1.0)
    w = s.w
    pz = parent(w.pz)
    nx, ny, nz = size(w.dx)
    if nz == size(pz, 3)                    # z not decomposed
        pv = view(p, 2:nx+1, 2:ny+1, 2:nz+1)
        thomas!(pv, nz - s.q, s.a, b, s.c, nothing, norm, w.dx, w.p2x, s.periodic_z, false)
    else                                    # x- or y-pencils
        pin = w.ipencil == 1 ? w.px : w.py
        parent(pin) .= view(p, 2:nx+1, 2:ny+1, 2:nz+1)
        w.ipencil == 1 && transpose!(w.py, w.px)
        transpose!(w.pz, w.py)
        thomas!(pz, size(pz, 3) - s.q, s.a, b, s.c, nothing, norm, w.d, w.p2, s.periodic_z, false)
        transpose!(w.py, w.pz)
        w.ipencil == 1 && transpose!(w.px, w.py)
        view(p, 2:nx+1, 2:ny+1, 2:nz+1) .= parent(pin)
    end
    p
end

# Helmholtz: p/alpha + lap(p) = rhs (solve_helmholtz)
function solve_helmholtz!(s::Solver, g, p, alpha, oned)
    add_bc_rhs!(p, s, g, alpha; dirs = oned ? (3:3) : (1:3))   # 1D: no x/y boundary terms
    alphai = alpha^(-1)
    bb = s.b .+ alphai
    oned ? solve_z!(s, p; b = bb, norm = alphai) : solve!(s, p; b = bb, norm = s.norm*alphai)
end

@inline lamv(lam, i, j) = lam[i, j]
@inline lamv(::Nothing, i, j) = 0.0

# tridiagonal solves along z over the first n points; i innermost so that every sweep runs over
# contiguous rows; pin replaces the last equation of the constant mode by p = 0
function thomas!(p, n, a, b, c, lam, norm, d, p2, periodic, pin)
    nx, ny = size(p, 1), size(p, 2)
    if periodic && n == 1
        @inbounds for j in 1:ny, i in 1:nx
            if lam === nothing
                p[i, j, 1] = p[i, j, 1]*(norm/b[1])
            else
                p[i, j, 1] = pin && lam[i, j] == 0 ? 0.0 : p[i, j, 1]*norm/(b[1] + lam[i, j])
            end
        end
        return p
    end
    nn = periodic ? n - 1 : n
    Threads.@threads for j in 1:ny
        @inbounds begin
            @simd for i in 1:nx
                z = 1/(b[1] + lamv(lam, i, j))
                d[i, j, 1] = c[1]*z
                p[i, j, 1] = p[i, j, 1]*norm*z
            end
            for k in 2:nn
                @simd for i in 1:nx
                    z = 1/(b[k] + lamv(lam, i, j) - a[k]*d[i, j, k-1])
                    d[i, j, k] = c[k]*z
                    p[i, j, k] = (p[i, j, k]*norm - a[k]*p[i, j, k-1])*z
                end
            end
            if pin && nn == n && n > 1
                for i in 1:nx
                    lamv(lam, i, j) == 0 && (d[i, j, n] = 0.0; p[i, j, n] = 0.0)
                end
            end
            for k in nn-1:-1:1
                @simd for i in 1:nx
                    p[i, j, k] = p[i, j, k] - d[i, j, k]*p[i, j, k+1]
                end
            end
        end
    end
    periodic || return p
    Threads.@threads for j in 1:ny
        @inbounds begin
            for k in 1:nn, i in 1:nx
                p2[i, j, k] = 0.0
            end
            for i in 1:nx
                p2[i, j, 1] = -a[1]
                p2[i, j, nn] = p2[i, j, nn] - c[nn]
                z = 1/(b[1] + lamv(lam, i, j))
                d[i, j, 1] = c[1]*z
                p2[i, j, 1] = p2[i, j, 1]*z
            end
            for k in 2:nn
                @simd for i in 1:nx
                    z = 1/(b[k] + lamv(lam, i, j) - a[k]*d[i, j, k-1])
                    d[i, j, k] = c[k]*z
                    p2[i, j, k] = (p2[i, j, k] - a[k]*p2[i, j, k-1])*z
                end
            end
            for k in nn-1:-1:1
                @simd for i in 1:nx
                    p2[i, j, k] = p2[i, j, k] - d[i, j, k]*p2[i, j, k+1]
                end
            end
            for i in 1:nx
                if pin && lamv(lam, i, j) == 0
                    p[i, j, nn+1] = 0.0
                else
                    p[i, j, nn+1] = (p[i, j, nn+1]*norm - c[nn+1]*p[i, j, 1] - a[nn+1]*p[i, j, nn]) /
                                    (b[nn+1] + lamv(lam, i, j) + c[nn+1]*p2[i, j, 1] + a[nn+1]*p2[i, j, nn])
                end
            end
            for k in 1:nn
                @simd for i in 1:nx
                    p[i, j, k] = p[i, j, k] + p2[i, j, k]*p[i, j, nn+1]
                end
            end
        end
    end
    p
end
