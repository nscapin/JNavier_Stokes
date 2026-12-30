function bulk_mean(A, r, g)
    s = 0.0
    @inbounds for k in 2:g.n[3]+1, j in 2:g.n[2]+1, i in 2:g.n[1]+1
        s += A[i, j, k]*r[k]
    end
    MPI.Allreduce(s, +, g.comm)
end

# smallest spacing for the viscous limit: z excluded with 1D implicit diffusion
function min_spacing(g, oned)
    d = min(g.dl[1], g.dl[2])
    oned || (d = min(d, minimum(1 ./ Array(g.dzfi))))
    MPI.Allreduce(d, min, g.comm)
end

# maximum allowed time step; alpha: largest scalar diffusivity; the single-precision constants are intended
function dt_max(g, visc, alpha, dlmin, u, v, w; imp3d = false)
    dxi, dyi = g.dli[1], g.dli[2]
    dzci, dzfi = g.dzci, g.dzfi
    dti = 0.0
    @inbounds for k in 2:g.n[3]+1, j in 2:g.n[2]+1, i in 2:g.n[1]+1
        ux = abs(u[i, j, k])
        vx = 0.25*abs(v[i, j, k] + v[i, j-1, k] + v[i+1, j, k] + v[i+1, j-1, k])
        wx = 0.25*abs(w[i, j, k] + w[i, j, k-1] + w[i+1, j, k] + w[i+1, j, k-1])
        dtix = ux*dxi + vx*dyi + wx*dzfi[k]
        uy = 0.25*abs(u[i, j, k] + u[i, j+1, k] + u[i-1, j+1, k] + u[i-1, j, k])
        vy = abs(v[i, j, k])
        wy = 0.25*abs(w[i, j, k] + w[i, j+1, k] + w[i, j+1, k-1] + w[i, j, k-1])
        dtiy = uy*dxi + vy*dyi + wy*dzfi[k]
        uz = 0.25*abs(u[i, j, k] + u[i-1, j, k] + u[i-1, j, k+1] + u[i, j, k+1])
        vz = 0.25*abs(v[i, j, k] + v[i, j-1, k] + v[i, j-1, k+1] + v[i, j, k+1])
        wz = abs(w[i, j, k])
        dtiz = uz*dxi + vz*dyi + wz*dzci[k]
        dti = max(dti, dtix, dtiy, dtiz)
    end
    dti = MPI.Allreduce(dti, max, g.comm)
    dti < eps() && (dti = 1.0)
    imp3d && return Float64(sqrt(3f0))/dti
    min(Float64(1.65f0/12f0)/max(visc, alpha)*dlmin^2, Float64(sqrt(3f0))/dti)
end

function divergence_norms(g, u, v, w)
    dmax = 0.0; dtot = 0.0
    @inbounds for k in 2:g.n[3]+1, j in 2:g.n[2]+1, i in 2:g.n[1]+1
        d = (w[i, j, k] - w[i, j, k-1])*g.dzfi[k] + (v[i, j, k] - v[i, j-1, k])*g.dli[2] +
            (u[i, j, k] - u[i-1, j, k])*g.dli[1]
        dmax = max(dmax, abs(d)); dtot += d*g.dl[1]*g.dl[2]/g.dzfi[k]
    end
    MPI.Allreduce(dtot, +, g.comm)/prod(g.l), MPI.Allreduce(dmax, max, g.comm)
end

# fixed-width scientific formats of the text outputs (24.16 and 16.7, 3-digit exponent)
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
