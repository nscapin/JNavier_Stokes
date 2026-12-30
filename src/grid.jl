# domain decomposition and grid; arrays 0:n+1 stored as 1:n+2

# glibc tanh: Julia's own differs by 1 ulp at some points
ctanh(x::Float64) = ccall((:tanh, "libm.so.6"), Float64, (Float64,), x)

function stretched_point(gtype, a, z0)
    a > eps() || return z0
    gtype == 2 && return 1.0*(1 + ctanh((z0 - 1)*a)/ctanh(a))
    gtype == 3 && return 1 - (1 + ctanh((1 - z0 - 1)*a)/ctanh(a))
    if gtype == 4
        return z0 <= 0.5 ? 0.5*(1 - 1 + ctanh(2a*(z0 - 0))/ctanh(a)) :
                           0.5*(1 + 1 + ctanh(2a*(z0 - 1))/ctanh(a))
    end
    0.5*(1 + ctanh((z0 - 0.5)*a)/ctanh(a/2))
end

# Pirozzoli & Orlandi, JCP 439 (2021), clustered at both walls
function stretched_point_natural(kg, nzg; kb = 32.0, alpha = pi/1.5, c_eta = 0.8, dyp = 0.05)
    n = nzg/2
    retau = 1/(1 + (n/kb)^2)*(dyp*n + (3/4*alpha*c_eta*n)^(4/3)*(n/kb)^2)
    k = 1.0*min(kg, nzg - kg)
    z = 1/(1 + (k/kb)^2)*(dyp*k + (3/4*alpha*c_eta*k)^(4/3)*(k/kb)^2)/(2*retau)
    kg > nzg - kg ? 1 - z : z
end

function grid_spacing(gtype, n, gr, lz, is_periodic, natural = false)
    o = 1                                   # z(k) -> z[k+o]
    zf = zeros(n + 2); zc = zeros(n + 2); dzf = zeros(n + 2); dzc = zeros(n + 2)
    for k in 1:n
        zf[k+o] = (natural ? stretched_point_natural(k, n) : stretched_point(gtype, gr, k/n))*lz
    end
    if abs(gr) < eps() && !natural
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

struct Grid{V}
    ng::NTuple{3,Int}; n::NTuple{3,Int}; lo::NTuple{3,Int}; hi::NTuple{3,Int}
    l::NTuple{3,Float64}; dl::NTuple{3,Float64}; dli::NTuple{3,Float64}
    ipencil::Int; dims::NTuple{2,Int}; periodic::NTuple{3,Bool}
    dzc::Vector{Float64}; dzf::Vector{Float64}; zc::Vector{Float64}; zf::Vector{Float64}   # local, 0:n+1
    dzc_g::Vector{Float64}; dzf_g::Vector{Float64}; zc_g::Vector{Float64}; zf_g::Vector{Float64}
    dzci_g::Vector{Float64}; dzfi_g::Vector{Float64}
    xc_g::Vector{Float64}; xf_g::Vector{Float64}; yc_g::Vector{Float64}; yf_g::Vector{Float64}
    dzci::V; dzfi::V; rdzm::V; rdzp::V                      # device copies for the kernels
    vol_c::Vector{Float64}; vol_f::Vector{Float64}
    is_bound::Matrix{Bool}
    drc::Matrix{NTuple{2,Float64}}; drf::Matrix{NTuple{2,Float64}}
    bc_vel::NTuple{3,BC}; bc_p::BC                          # boundary conditions of u, v, w and p
    comm::MPI.Comm; topo::Any                               # topo: 2D topology of the pencils
end

# processor grid along the two decomposed directions; dims = (0, 0): the most square one that divides ng
function choose_dims(dims, ng, ipt, np)
    if all(dims .== 0)
        any(ng .== 1) && return ng[1] == 1 ? (1, np) : ng[3] == 1 ? (np, 1) : (1, 1)
        cands = [(a, np ÷ a) for a in 1:np if np % a == 0 && ng[ipt[1]] % a == 0 && ng[ipt[2]] % (np ÷ a) == 0]
        isempty(cands) && error("no processor grid of $np tasks divides ng = $ng")
        return cands[argmin([abs(a - b) + 0.5*(a > b) for (a, b) in cands])]
    end
    dims
end

function Grid(prm)
    ng = prm.ng
    ipa = prm.ipencil_axis
    ipt = Tuple(d for d in 1:3 if d != ipa)
    np = MPI.Comm_size(MPI.COMM_WORLD)
    dims = choose_dims(prm.dims, ng, ipt, np)
    prod(dims) == np || error("dims = $dims does not match $np MPI tasks")
    pd = ntuple(d -> d == ipa ? 1 : dims[findfirst(==(d), ipt)], 3)
    n = ng .÷ pd
    n .* pd == ng || error("ng = $ng must be divisible by the processor grid $pd")
    per = ntuple(d -> prm.cbcpre[1, d] == prm.cbcpre[2, d] == 'P', 3)
    _, _, _, coords, comm = init_global_grid(n[1] + 2, n[2] + 2, n[3] + 2; dimx = pd[1], dimy = pd[2], dimz = pd[3],
                                             periodx = per[1], periody = per[2], periodz = per[3],
                                             reorder = 0, quiet = true, init_MPI = !MPI.Initialized())
    lo = Tuple(coords .* n .+ 1); hi = lo .+ n .- 1
    l = prm.l
    dl = l ./ ng; dli = dl .^ (-1)
    dzc_g, dzf_g, zc_g, zf_g = grid_spacing(prm.gtype, ng[3], prm.gr, l[3], per[3], prm.is_gridpoint_natural_channel)
    kk = lo[3]:lo[3]+n[3]+1                                 # local 0:n+1 in the global 0:ng+1 arrays
    dzc, dzf, zc, zf = dzc_g[kk], dzf_g[kk], zc_g[kk], zf_g[kk]
    dzci = dzc .^ (-1); dzfi = dzf .^ (-1)
    rdzm = dzci ./ dzfi; rdzp = [k < n[3] + 2 ? dzci[k]/dzfi[k+1] : 0.0 for k in eachindex(dzci)]
    vol_c = @. dl[1]*dl[2]*dzc/(l[1]*l[2]*l[3]); vol_f = @. dl[1]*dl[2]*dzf/(l[1]*l[2]*l[3])
    xg(d, s) = [(k - s)*dl[d] for k in 0:ng[d]+1]
    is_bound = [coords[d] == (ib == 1 ? 0 : pd[d] - 1) for ib in 1:2, d in 1:3]
    ds = (fill(dl[1], n[1] + 2), fill(dl[2], n[2] + 2))
    drc = [bc_dist(n[d], ib - 1, true,  d < 3 ? ds[d] : dzc) for ib in 1:2, d in 1:3]
    drf = [bc_dist(n[d], ib - 1, false, d < 3 ? ds[d] : dzf) for ib in 1:2, d in 1:3]
    topo = MPITopology{2}(MPI.Cart_sub(comm, [d != ipa for d in 1:3]))
    dev(x) = Data.Array(x)
    Grid(ng, n, lo, hi, l, dl, dli, ipa, dims, per, dzc, dzf, zc, zf,
         dzc_g, dzf_g, zc_g, zf_g, dzc_g .^ (-1), dzf_g .^ (-1), xg(1, 0.5), xg(1, 0.0), xg(2, 0.5), xg(2, 0.0),
         dev(dzci), dev(dzfi), dev(rdzm), dev(rdzp), vol_c, vol_f, is_bound, drc, drf,
         ntuple(c -> BC(prm.cbcvel[:, :, c], prm.bcvel[:, :, c], c), 3), BC(prm.cbcpre, prm.bcpre), comm, topo)
end

# grid files: geometry.out, grid.bin, grid.out
function save_grid(g, datadir)
    ng = g.ng
    open(joinpath(datadir, "geometry.out"), "w") do io
        println(io, " ", join(ng, " "))
        println(io, join((" " * fes(x) for x in g.l)))
    end
    r = 2:ng[3]+1
    open(io -> write(io, g.dzc_g[r], g.dzf_g[r], g.zc_g[r], g.zf_g[r]), joinpath(datadir, "grid.bin"), "w")
    open(joinpath(datadir, "grid.out"), "w") do io
        for k in 1:ng[3]+2
            println(io, join((" " * fes(x) for x in (0.0, g.zf_g[k], g.zc_g[k], g.dzf_g[k], g.dzc_g[k]))))
        end
    end
end
