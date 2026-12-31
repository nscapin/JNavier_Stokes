# # Poisson and Helmholtz solver
#
# The pressure correction solves the discrete Poisson equation $L \phi = f$, and the implicit
# diffusion solves Helmholtz equations $(L + \sigma) u = f$, where $L$ is the second-order
# seven-point Laplacian of `stencil.jl`. Since the grid is uniform in $x$ and $y$, the one-dimensional
# second-difference operators along these directions are diagonalized by trigonometric transforms:
# the discrete Fourier transform for periodic conditions, and the cosine and sine transforms of FFTW
# (`REDFT`, `RODFT`) for Neumann and Dirichlet ones. After transforming in $x$ and $y$, each pair of
# wavenumbers $(l, m)$ leaves a tridiagonal system along the stretched $z$ direction,
#
# $$
# a_k \hat\phi_{k-1} + (b_k + \lambda_l + \lambda_m)\, \hat\phi_k + c_k \hat\phi_{k+1} = \hat f_k,
# $$
#
# solved with the Thomas algorithm (or its periodic variant). The data are redistributed between
# $x$-, $y$- and $z$-pencils with PencilArrays, so each transform and each tridiagonal solve runs
# on data that are local to the task.
#
# Every direction is described by its two boundary types and by `cf[d]`: `'c'` for a cell-centred
# field and `'f'` for a face field along `d` (the velocity component normal to the faces). The two
# cases have different unknowns near the boundary, and so different eigenvalues and transforms.

# ## Eigenvalues and transforms
#
# The eigenvalues of the second-difference operator with unit spacing, $-2(1 - \cos\theta_l)$, with
# the angles $\theta_l$ that match the boundary conditions. They are multiplied by $1/\Delta^2$ in
# `Solver`. For a face field the last point is not an unknown (a boundary face, or a value that
# follows from the others), so only $n - 1$ eigenvalues are set and the last one stays zero.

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

# The FFTW kinds of the forward and backward transforms for each pair of boundary conditions, and
# what is needed for the normalization: along a direction of $n$ points, a forward and backward
# transform multiply the data by `n1 * (n + n2 - iexcl)`. `iexcl = 1` means the last point is excluded from the
# transform. The periodic case uses the real-to-halfcomplex transform, which keeps the data real.
# The mixed case of a face field has no FFTW kind of its own and is computed through a longer
# cosine transform (`fft_pre!`, `fft_post!`).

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

# ## The tridiagonal system along z
#
# The coefficients of the $z$ part of the Laplacian, from the global inverse spacings (array index
# = grid index + 1). For a cell-centred field, row $k$ is
# $a_k = 1/(\Delta z^f_k \Delta z^c_{k-1})$, $c_k = 1/(\Delta z^f_k \Delta z^c_k)$; for a face
# field $a_k = 1/(\Delta z^c_k \Delta z^f_k)$, $c_k = 1/(\Delta z^c_k \Delta z^f_{k+1})$. The diagonal is $b = -(a + c)$, and the
# boundary conditions are folded into the first and last rows: for a cell-centred field the
# ghost value is $-\phi_1$ (Dirichlet) or $+\phi_1$ (Neumann), which changes $b$ by $\mp a$. For a
# face field a Dirichlet boundary face is known and does not enter the matrix, while a Neumann one
# equals its neighbour; at the upper side the last unknown is the face $n - 1$. The known parts of
# the ghost values go to the right-hand side through `boundary_rhs`. A single periodic point has
# no $z$ coupling and all coefficients are zero.

function tridiag(bc, n, hzc, hzf, cf)
    a = zeros(n); b = zeros(n); c = zeros(n)
    n == 1 && bc[1] == bc[2] == 'P' && return a, b, c
    for k in 1:n
        if cf == 'c'
            a[k] = hzf[k+1]*hzc[k]; c[k] = hzf[k+1]*hzc[k+1]
        else
            a[k] = hzf[k+1]*hzc[k+1]; c[k] = hzf[k+2]*hzc[k+1]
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

# The constant that the boundary value adds to the first (`ib = 1`) or last (`ib = 2`) row of the
# right-hand side, $-(\text{known part of the ghost value}) / (\Delta^c \Delta^f)$, with `dlc`,
# `dlf` the two spacings of the boundary row. For a cell-centred field with Dirichlet value $r$ the
# ghost value is $2r - \phi_1$, which gives $-2r/(\Delta^c\Delta^f)$; with a face field it is the
# boundary face itself, $-r/(\Delta^c\Delta^f)$. Neumann gives $\pm \Delta\, r / (\Delta^c\Delta^f)$
# with the sign of the outward normal.

function boundary_rhs(cbc, bc, dlc, dlf, cf)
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

# ## Pencils
#
# The pencil decomposition. The field lives in one orientation, given by `pencil_dir` (the
# direction that is not split among tasks); the transforms need $x$-pencils for the $x$ transform,
# $y$-pencils for the $y$ transform and $z$-pencils for the tridiagonal solve. `d` and `p2` are
# work arrays of the Thomas algorithm in the $z$-pencil shape; `dx`, `p2x` have the shape of the
# local field, for the $z$ solves of the implicit diffusion when $z$ is not split. All of them live
# where the fields live, and so do the transposes and the tridiagonal solves.

struct PencilWork{PX,PY,PZ,A}
    px::PX; py::PY; pz::PZ
    pencil_dir::Int
    d::A; p2::A         # z-pencil shape
    dx::A; p2x::A       # field shape, for z solves without transposes
end

function PencilWork(topo, ng, pencil_dir = 1)
    pen_x = Pencil(MEM[], topo, ng, (2, 3))
    pen_y = Pencil(pen_x; decomp_dims = (1, 3))
    pen_z = Pencil(pen_x; decomp_dims = (1, 2))
    px, py, pz = (PencilArray{Float64}(undef, q) for q in (pen_x, pen_y, pen_z))
    pin = (px, py, pz)[pencil_dir]
    z(a) = zerofield(size(parent(a)))
    PencilWork(px, py, pz, pencil_dir, z(pz), z(pz), z(pin), z(pin))
end

# Copy the interior of a field into its own pencil and transpose to $x$-pencils (from $z$ the path
# goes through $y$), and back.

function to_x!(w, p)
    pin = (w.px, w.py, w.pz)[w.pencil_dir]
    nx, ny, nz = size(parent(pin))
    parent(pin) .= view(p, 2:nx+1, 2:ny+1, 2:nz+1)
    w.pencil_dir == 3 && transpose!(w.py, w.pz)
    w.pencil_dir >= 2 && transpose!(w.px, w.py)
end

function from_x!(p, w)
    w.pencil_dir >= 2 && transpose!(w.py, w.px)
    w.pencil_dir == 3 && transpose!(w.pz, w.py)
    pin = (w.px, w.py, w.pz)[w.pencil_dir]
    nx, ny, nz = size(parent(pin))
    view(p, 2:nx+1, 2:ny+1, 2:nz+1) .= parent(pin)
end

# ## Transforms along x and y
#
# One transformed direction, with in-place FFTW plans. The plans act on the whole pencil array, on
# its first $n - 1$ points (`iexcl = 1`), or, in the mixed case, on a separate work array of length
# $2n - 1$. `rev` marks the DN case, done as ND on the reversed sequence; `nnface` marks a face field
# with Neumann conditions on both sides, whose excluded last point is copied from its neighbour
# after the backward transform.
#
# The plans act on `h = host(pencil)`: the pencil itself on the CPU, a host copy on a GPU. A device
# transform (cuFFT and friends, with the cosine transforms done through complex FFTs) will replace
# the copy.

struct Axis{H,A,P}
    h::H; arr::A; fwd::P; bwd::P
    mixed::Bool; rev::Bool; nnface::Bool
end

function Axis(p, dim, bc, cf)
    a = host(p)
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
    Axis(a, arr, FFTW.plan_r2r!(arr, kf, dim; flags = FFTW.ESTIMATE),
         FFTW.plan_r2r!(arr, kb, dim; flags = FFTW.ESTIMATE),
         mixed, bc[1]*bc[2] == "DN", cf == 'f' && bc[1]*bc[2] == "NN")
end

# All that a solve needs: the transforms, the eigenvalues $\lambda_l + \lambda_m$ for the
# wavenumbers held by this task in the $z$-pencils, the tridiagonal coefficients, the FFT
# normalization, the boundary terms `rhsb` and the boundary description. `q = 1` when the last
# $z$ point of a face field is not an unknown; `singular` is set by the caller when the problem has
# only Neumann and periodic conditions, so that the constant mode must be fixed.
#
# In the constructor, the boundary terms are built from the spacings of the boundary rows: uniform
# in $x$ and $y$, and along $z$ the spacings of the first and last unknowns (shifted by one for a
# face field).

struct Solver{W,AX,AY,L,V}
    w::W; ax::AX; ay::AY
    lambdaxy::L                        # eigenvalues and tridiagonal coefficients, on the device
    a::V; b::V; c::V
    norm::Float64
    rhsb::Matrix{Float64}              # (side, dir), added at the boundary planes
    cbc::Matrix{Char}; cf::NTuple{3,Char}
    q::Int; periodic_z::Bool; singular::Bool
end

function Solver(w::PencilWork, ng, hl, hzc_glob, hzf_glob, cbc, bc, cf; singular = false)
    px, py = parent(w.px), parent(w.py)
    ax = Axis(px, 1, cbc[:, 1], cf[1])
    ay = Axis(py, 2, cbc[:, 2], cf[2])
    norm = 1.0
    for d in 1:2
        _, _, n1, n2, iexcl = fft_kinds(cbc[:, d], cf[d])
        norm = norm*n1*(ng[d] + n2 - iexcl)
    end
    norm = norm^(-1)
    lx = eigenvalues(ng[1], cbc[:, 1], cf[1])*hl[1]^2
    ly = eigenvalues(ng[2], cbc[:, 2], cf[2])*hl[2]^2
    rx, ry = range_local(pencil(w.pz))[1:2]
    lambdaxy = [lx[i] + ly[j] for i in rx, j in ry]
    a, b, c = tridiag(cbc[:, 3], ng[3], hzc_glob, hzf_glob, cf[3])
    dl = hl .^ (-1); dzc = hzc_glob .^ (-1); dzf = hzf_glob .^ (-1)
    n3 = ng[3]
    dlc3 = cf[3] == 'c' ? (dzc[1], dzc[n3+1]) : (dzc[2], dzc[n3])
    rhsb = hcat(boundary_rhs(cbc[:, 1], bc[:, 1], (dl[1], dl[1]), (dl[1], dl[1]), cf[1]),
                boundary_rhs(cbc[:, 2], bc[:, 2], (dl[2], dl[2]), (dl[2], dl[2]), cf[2]),
                boundary_rhs(cbc[:, 3], bc[:, 3], dlc3, (dzf[2], dzf[n3+1]), cf[3]))
    q = cf[3] == 'f' && cbc[2, 3] != 'P' ? 1 : 0
    Solver(w, ax, ay, device(lambdaxy), device(a), device(b), device(c), norm, rhsb, Matrix(cbc), cf, q,
           cbc[1, 3] == cbc[2, 3] == 'P', singular)
end

# The mixed Neumann/Dirichlet transform of a face field (a DCT-VIII) is obtained from a cosine
# transform of length $2m + 1$, where $m = n - 1$ is the number of unknowns. Forward: the data are
# written into the work array as an odd sequence, $w_i = a_i$, $w_{2m+2-i} = -a_i$, with a zero in
# the middle, and the coefficients are half the even entries of the result. Backward: the
# coefficients go into the even entries and the first $m$ outputs are the result. With `rev` the
# sequence is reversed on the way in (forward) or out (backward). The extra point $m + 1$ is set to
# zero, or, for the backward DN case, copied from its neighbour.

function fft_pre!(w, a, dim, fwd, rev)
    m = size(a, dim) - 1; nf = 2m + 1
    fill!(w, 0.0)
    if dim == 1
        @foreach host (1:m, axes(a, 2), axes(a, 3)) begin
            if fwd
                ii = rev ? m - i + 1 : i
                w[i, j, k] = a[ii, j, k]; w[nf-i+1, j, k] = -a[ii, j, k]
            else
                w[2i, j, k] = a[i, j, k]
            end
        end
    else
        @foreach host (axes(a, 1), 1:m, axes(a, 3)) begin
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
        r = (1:m, axes(a, 2), axes(a, 3))
        @foreach y|z host r begin
            @foreach x r fwd ? (a[i, j, k] = 0.5*w[2i, j, k]) : (a[rev ? m - i + 1 : i, j, k] = w[i, j, k])
            a[m+1, j, k] = fwd || !rev ? 0.0 : a[m, j, k]
        end
    else
        r = (axes(a, 1), 1:m, axes(a, 3))
        @foreach host r fwd ? (a[i, j, k] = 0.5*w[i, 2j, k]) : (a[i, rev ? m - j + 1 : j, k] = w[i, j, k])
        @foreach x|z host r a[i, m+1, k] = fwd || !rev ? 0.0 : a[i, m, k]
    end
end

transform!(ax::Axis, p, dim, fwd) = host!(a -> transform_host!(ax, a, dim, fwd), p, ax.h)

function transform_host!(ax::Axis, a, dim, fwd)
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

# ## Solving
#
# `solve!` overwrites the right-hand side `p` (a field with one ghost layer) with the solution of
# $(L + \sigma)\, p = \text{rhs}$: transforms in $x$ and $y$, tridiagonal solves in $z$, inverse
# transforms. For the Poisson equation $\sigma = 0$; the Helmholtz solves pass a shifted diagonal
# `b` and a different `norm`, the factor applied to the right-hand side (by default the FFT
# normalization).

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

# For the implicit diffusion in $z$ only there are no transforms: tridiagonal solves along $z$
# with no eigenvalue shift. If $z$ is not split among tasks they run directly on the interior of the
# field; otherwise the data go to $z$-pencils and back.

function solve_z!(s::Solver, p; b = s.b, norm = 1.0)
    w = s.w
    pz = parent(w.pz)
    nx, ny, nz = size(w.dx)
    if nz == size(pz, 3)                    # z not decomposed
        pv = view(p, 2:nx+1, 2:ny+1, 2:nz+1)
        thomas!(pv, nz - s.q, s.a, b, s.c, nothing, norm, w.dx, w.p2x, s.periodic_z, false)
    else                                    # x- or y-pencils
        pin = w.pencil_dir == 1 ? w.px : w.py
        parent(pin) .= view(p, 2:nx+1, 2:ny+1, 2:nz+1)
        w.pencil_dir == 1 && transpose!(w.py, w.px)
        transpose!(w.pz, w.py)
        thomas!(pz, size(pz, 3) - s.q, s.a, b, s.c, nothing, norm, w.d, w.p2, s.periodic_z, false)
        transpose!(w.py, w.pz)
        w.pencil_dir == 1 && transpose!(w.px, w.py)
        view(p, 2:nx+1, 2:ny+1, 2:nz+1) .= parent(pin)
    end
    p
end

# The Helmholtz equation of the implicit diffusion, $(1 + \alpha L)\, p = \text{rhs}$ with
# $\alpha = -\tfrac12 \nu \Delta t_k$, is solved as $(L + 1/\alpha)\, p = \text{rhs}/\alpha$: the
# diagonal is shifted by $1/\alpha$ and the right-hand side, including the boundary terms (added
# with the factor $\alpha$), is scaled by $1/\alpha$. In the $z$-only case only the $z$ boundaries
# contribute.

function solve_helmholtz!(s::Solver, g, p, alpha, oned)
    add_bc_rhs!(p, s, g, alpha; dirs = oned ? (3:3) : (1:3))   # 1D: no x/y boundary terms
    alphai = alpha^(-1)
    bb = s.b .+ alphai
    oned ? solve_z!(s, p; b = bb, norm = alphai) : solve!(s, p; b = bb, norm = s.norm*alphai)
end

@inline lamv(lam, i, j) = lam[i, j]
@inline lamv(::Nothing, i, j) = 0.0

# ## Thomas algorithm
#
# Tridiagonal solves along $z$ for all the columns $(i, j)$ at once, on the first `n` points, with
# the right-hand side scaled by `norm` during the forward sweep. Each column is one iteration of
# `@foreach x|y`, with the whole sweep in `k` inside: on a GPU one thread per column, and
# neighbouring threads read neighbouring memory at each `k`. `lam` is the eigenvalue shift of each
# column (`nothing` for none).
#
# When the problem is singular (`pin`), the mode with zero eigenvalue is determined up to a
# constant; its last equation is replaced by $\hat p_n = 0$.
#
# For periodic conditions the system is cyclic. The first $n - 1$ unknowns are written as
# $p = p^{(1)} + p_n\, p^{(2)}$, where $p^{(1)}$ solves the open system with the actual right-hand
# side and $p^{(2)}$ the same system with the corner coefficients $-a_1$, $-c_{n-1}$ as right-hand
# side; the last equation then gives $p_n$. With a single point the solve reduces to a division.

function thomas!(p, n, a, b, c, lam, norm, d, p2, periodic, pin)
    r = (axes(p, 1), axes(p, 2), 1:n)
    if periodic && n == 1
        @foreach x|y r p[i, j, 1] = lam === nothing ? p[i, j, 1]*(norm/b[1]) :
                                     pin && lam[i, j] == 0 ? 0.0 : p[i, j, 1]*norm/(b[1] + lam[i, j])
        return p
    end
    nn = periodic ? n - 1 : n
    @foreach x|y r begin
        z = 1/(b[1] + lamv(lam, i, j))
        d[i, j, 1] = c[1]*z
        p[i, j, 1] = p[i, j, 1]*norm*z
        for k in 2:nn
            z = 1/(b[k] + lamv(lam, i, j) - a[k]*d[i, j, k-1])
            d[i, j, k] = c[k]*z
            p[i, j, k] = (p[i, j, k]*norm - a[k]*p[i, j, k-1])*z
        end
        pin && nn == n && n > 1 && lamv(lam, i, j) == 0 && (d[i, j, n] = 0.0; p[i, j, n] = 0.0)
        for k in nn-1:-1:1
            p[i, j, k] = p[i, j, k] - d[i, j, k]*p[i, j, k+1]
        end
        if periodic          # second solution with the corner terms as right-hand side, then the last unknown
            for k in 1:nn
                p2[i, j, k] = 0.0
            end
            p2[i, j, 1] = -a[1]
            p2[i, j, nn] = p2[i, j, nn] - c[nn]
            z = 1/(b[1] + lamv(lam, i, j))
            d[i, j, 1] = c[1]*z
            p2[i, j, 1] = p2[i, j, 1]*z
            for k in 2:nn
                z = 1/(b[k] + lamv(lam, i, j) - a[k]*d[i, j, k-1])
                d[i, j, k] = c[k]*z
                p2[i, j, k] = (p2[i, j, k] - a[k]*p2[i, j, k-1])*z
            end
            for k in nn-1:-1:1
                p2[i, j, k] = p2[i, j, k] - d[i, j, k]*p2[i, j, k+1]
            end
            p[i, j, nn+1] = pin && lamv(lam, i, j) == 0 ? 0.0 :
                (p[i, j, nn+1]*norm - c[nn+1]*p[i, j, 1] - a[nn+1]*p[i, j, nn]) /
                (b[nn+1] + lamv(lam, i, j) + c[nn+1]*p2[i, j, 1] + a[nn+1]*p2[i, j, nn])
            for k in 1:nn
                p[i, j, k] = p[i, j, k] + p2[i, j, k]*p[i, j, nn+1]
            end
        end
    end
    p
end
