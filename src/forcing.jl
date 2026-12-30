# bulk velocity forcing: by the bulk mean, or by the wall shear stress

function bulk_forcing(u, v, w, forced, velf, g)
    ntuple(d -> forced[d] ? velf[d] - bulk_mean((u, v, w)[d], d == 3 ? g.vol_c : g.vol_f, g) : 0.0, 3)
end

function add_forcing!(u, v, w, forced, f, g)
    ri = ntuple(d -> 2:g.n[d]+1, 3)
    for (d, a) in enumerate((u, v, w))
        forced[d] && launch!(add_const!, ri, a, f[d])
    end
end

# wall shear stresses averaged over each wall, tau[ib, idir, comp] (zero along periodic directions);
# tau[1, ...] holds the upper wall and tau[2, ...] the lower one
function wall_stress(u, v, w, cmpt, g, cbcpre, visc)
    n, dxi, dyi, (lx, ly, lz) = g.n, g.dli[1], g.dli[2], g.l
    nx, ny, nz = n
    dzci, dzfi = Array(g.dzci), Array(g.dzfi)
    wall(d, ib) = g.is_bound[ib, d] && cbcpre[1, d]*cbcpre[2, d] != "PP"
    t = zeros(2, 3, 3)                                   # (m, p) -> (1, 2)
    # u: walls normal to y and z
    if cmpt[1]
        wall(2, 1) && (t[2, 2, 1] = sum(((u[i+1, 2, k+1] - u[i+1, 1, k+1])*dyi*visc)/(dxi*dzfi[k+1]*lx*lz) for k in 1:nz for i in 1:nx; init = 0.0))
        wall(2, 2) && (t[1, 2, 1] = sum(((u[i+1, ny+1, k+1] - u[i+1, ny+2, k+1])*dyi*visc)/(dxi*dzfi[k+1]*lx*lz) for k in 1:nz for i in 1:nx; init = 0.0))
        wall(3, 1) && (t[2, 3, 1] = sum(((u[i+1, j+1, 2] - u[i+1, j+1, 1])*dzci[1]*visc)/(dxi*dyi*lx*ly) for j in 1:ny for i in 1:nx; init = 0.0))
        wall(3, 2) && (t[1, 3, 1] = sum(((u[i+1, j+1, nz+1] - u[i+1, j+1, nz+2])*dzci[nz+1]*visc)/(dxi*dyi*lx*ly) for j in 1:ny for i in 1:nx; init = 0.0))
    end
    if cmpt[2]
        wall(1, 1) && (t[2, 1, 2] = sum(((v[2, j+1, k+1] - v[1, j+1, k+1])*dxi*visc)/(dyi*dzfi[k+1]*ly*lz) for k in 1:nz for j in 1:ny; init = 0.0))
        wall(1, 2) && (t[1, 1, 2] = sum(((v[nx+1, j+1, k+1] - v[nx+2, j+1, k+1])*dxi*visc)/(dyi*dzfi[k+1]*ly*lz) for k in 1:nz for j in 1:ny; init = 0.0))
        wall(3, 1) && (t[2, 3, 2] = sum(((v[i+1, j+1, 2] - v[i+1, j+1, 1])*dzci[1]*visc)/(dxi*dyi*lx*ly) for j in 1:ny for i in 1:nx; init = 0.0))
        wall(3, 2) && (t[1, 3, 2] = sum(((v[i+1, j+1, nz+1] - v[i+1, j+1, nz+2])*dzci[nz+1]*visc)/(dxi*dyi*lx*ly) for j in 1:ny for i in 1:nx; init = 0.0))
    end
    if cmpt[3]
        wall(1, 1) && (t[2, 1, 3] = sum(((w[2, j+1, k+1] - w[1, j+1, k+1])*dxi*visc)/(dyi*dzci[k+1]*ly*lz) for k in 1:nz for j in 1:ny; init = 0.0))
        wall(1, 2) && (t[1, 1, 3] = sum(((w[nx+1, j+1, k+1] - w[nx+2, j+1, k+1])*dxi*visc)/(dyi*dzci[k+1]*ly*lz) for k in 1:nz for j in 1:ny; init = 0.0))
        wall(2, 1) && (t[2, 2, 3] = sum(((w[i+1, 2, k+1] - w[i+1, 1, k+1])*dyi*visc)/(dxi*dzci[k+1]*lx*lz) for k in 1:nz for i in 1:nx; init = 0.0))
        wall(2, 2) && (t[1, 2, 3] = sum(((w[i+1, ny+1, k+1] - w[i+1, ny+2, k+1])*dyi*visc)/(dxi*dzci[k+1]*lx*lz) for k in 1:nz for i in 1:nx; init = 0.0))
    end
    MPI.Allreduce!(t, +, g.comm)
    t
end

# forcing balancing exactly the wall shear over a Runge-Kutta substage (bulk_forcing_wall_shear, relax_time = 0)
mutable struct WallStress
    tau::Array{Float64,3}; tauo::Array{Float64,3}
    alpha_s::Vector{Float64}; gmean_s::Vector{Float64}; gg::Vector{Vector{Float64}}
end

WallStress() = WallStress(zeros(2, 3, 3), zeros(2, 3, 3), fill(floatmax(), 3), zeros(3), [Float64[] for _ in 1:3])

function wall_stress_forcing!(ws, irk, rkc, dt, u, v, w, prm, g)
    f1, f2 = rkc[1]*dt, rkc[2]*dt
    f12 = f1 + f2
    l = g.l
    sumt(t, d) = (t[1, d] + t[2, d])/l[d]
    tw = [sumt(view(ws.tau, :, :, c), d) for d in 1:3, c in 1:3]
    two = [sumt(view(ws.tauo, :, :, c), d) for d in 1:3, c in 1:3]
    forced = prm.is_forced
    f = zeros(3)
    if !(prm.is_impdiff && prm.cbcpre[1, 3]*prm.cbcpre[2, 3] != "PP")
        for d in 1:3
            forced[d] || continue
            f[d] = 0.0 - f12*prm.bforce[d] + (f1*(tw[1, d] + tw[2, d] + tw[3, d]) + f2*(two[1, d] + two[2, d] + two[3, d]))
        end
        add_forcing!(u, v, w, forced, f, g)
        return Tuple(f)
    end
    # walls along z with implicit diffusion: forcing as f*g(z), (1 + alpha*lap_z) g = 1
    alpha = -0.5*prm.visc*((rkc[1] + rkc[2])*dt)
    if abs(alpha - ws.alpha_s[irk]) > 0
        ws.alpha_s[irk] = alpha
        ng3 = g.ng[3]; dzci, dzfi = g.dzci_g, g.dzfi_g    # global, 0:ng+1 -> 1:ng+2
        aa = [alpha*dzfi[k+1]*dzci[k] for k in 1:ng3]
        cc = [alpha*dzfi[k+1]*dzci[k+1] for k in 1:ng3]
        bb = @. 1 - aa - cc
        bb[1] = bb[1] - aa[1]; bb[ng3] = bb[ng3] - cc[ng3]
        gz = ones(ng3)
        for k in 2:ng3
            m = aa[k]/bb[k-1]
            bb[k] = bb[k] - m*cc[k-1]
            gz[k] = gz[k] - m*gz[k-1]
        end
        gz[ng3] = gz[ng3]/bb[ng3]
        for k in ng3-1:-1:1
            gz[k] = (gz[k] - cc[k]*gz[k+1])/bb[k]
        end
        s = 0.0
        for k in 1:ng3
            s += gz[k]/dzfi[k+1]
        end
        ws.gmean_s[irk] = s/l[3]
        ws.gg[irk] = [0.0; gz[g.lo[3]:g.lo[3]+g.n[3]-1]; 0.0]
    end
    for (c, a) in ((1, u), (2, v))
        forced[c] && boundary!(g, a => g.bc_vel[c]; dirs = 3:3, halo = false)
    end
    tau_i = wall_stress(u, v, w, forced, g, prm.cbcpre, prm.visc)
    for d in 1:3
        forced[d] || continue
        f[d] = (0.0 - f12*prm.bforce[d] + (f1*(tw[1, d] + tw[2, d]) + f2*(two[1, d] + two[2, d])) +
                0.5*f12*(tw[3, d] + (tau_i[1, 3, d] + tau_i[2, 3, d])/l[3]))/ws.gmean_s[irk]
    end
    ri = ntuple(d -> 2:g.n[d]+1, 3)
    forced[1] && launch!(add_profile_z!, ri, u, f[1], ws.gg[irk])
    forced[2] && launch!(add_profile_z!, ri, v, f[2], ws.gg[irk])
    Tuple(f)
end
