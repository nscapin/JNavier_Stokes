# momentum, divergence, projection and pressure update
# kernel index = grid index + 1 (one ghost layer); z metrics stored 0:n+1 -> 1:n+2
# point functions, launched over a range; ParallelStencil's Threads loop does not vectorize them

function launch!(f::F, r, args...) where F
    ri, rj, rk = r
    Threads.@threads for k in rk
        for j in rj
            @inbounds @simd ivdep for i in ri
                f(args..., i, j, k)
            end
        end
    end
end

# mode: Val(:exp) all explicit; Val(:imp) diffusion into dud; Val(:imp1d) only z diffusion into dud
Base.@propagate_inbounds function momentum_rhs!(du, dv, dw, dud, dvd, dwd, u, v, w, dxi, dyi, dzci, dzfi, rdzm, rdzp, visc,
                                              ::Val{M}, i, j, k) where M
    u_ccm = u[i, j, k-1]; u_pcm = u[i+1, j, k-1]; u_cpm = u[i, j+1, k-1]
    u_cmc = u[i, j-1, k]; u_pmc = u[i+1, j-1, k]; u_mcc = u[i-1, j, k]
    u_ccc = u[i, j, k];   u_pcc = u[i+1, j, k];   u_mpc = u[i-1, j+1, k]
    u_cpc = u[i, j+1, k]; u_cmp = u[i, j-1, k+1]; u_mcp = u[i-1, j, k+1]; u_ccp = u[i, j, k+1]
    v_ccm = v[i, j, k-1]; v_pcm = v[i+1, j, k-1]; v_cpm = v[i, j+1, k-1]
    v_cmc = v[i, j-1, k]; v_pmc = v[i+1, j-1, k]; v_mcc = v[i-1, j, k]
    v_ccc = v[i, j, k];   v_pcc = v[i+1, j, k];   v_mpc = v[i-1, j+1, k]
    v_cpc = v[i, j+1, k]; v_cmp = v[i, j-1, k+1]; v_mcp = v[i-1, j, k+1]; v_ccp = v[i, j, k+1]
    w_ccm = w[i, j, k-1]; w_pcm = w[i+1, j, k-1]; w_cpm = w[i, j+1, k-1]
    w_cmc = w[i, j-1, k]; w_pmc = w[i+1, j-1, k]; w_mcc = w[i-1, j, k]
    w_ccc = w[i, j, k];   w_pcc = w[i+1, j, k];   w_mpc = w[i-1, j+1, k]
    w_cpc = w[i, j+1, k]; w_cmp = w[i, j-1, k+1]; w_mcp = w[i-1, j, k+1]; w_ccp = w[i, j, k+1]
    dzci_c = dzci[k]; dzci_m = dzci[k-1]; dzfi_c = dzfi[k]; dzfi_p = dzfi[k+1]
    rm = rdzm[k]; rp = rdzp[k]

    dudxp = (u_pcc - u_ccc)*dxi;    dudxm = (u_ccc - u_mcc)*dxi
    dudyp = (u_cpc - u_ccc)*dyi;    dudym = (u_ccc - u_cmc)*dyi
    dudzp = (u_ccp - u_ccc)*dzci_c; dudzm = (u_ccc - u_ccm)*dzci_m
    uuip = 0.25*(u_ccc + u_pcc)*u_pcc; uuim = 0.25*(u_ccc + u_mcc)*u_mcc
    vujp = 0.25*(v_ccc + v_pcc)*u_cpc; vujm = 0.25*(v_cmc + v_pmc)*u_cmc
    wukp = 0.25*(w_ccc + w_pcc)*u_ccp; wukm = 0.25*(w_ccm + w_pcm)*u_ccm
    dudtd_xy = visc*(dudxp - dudxm)*dxi + visc*(dudyp - dudym)*dyi
    dudtd_z  = visc*(dudzp - dudzm)*dzfi_c
    dudt     = -(uuip - uuim)*dxi - (vujp - vujm)*dyi - (wukp - wukm)*dzfi_c

    dvdxp = (v_pcc - v_ccc)*dxi;    dvdxm = (v_ccc - v_mcc)*dxi
    dvdyp = (v_cpc - v_ccc)*dyi;    dvdym = (v_ccc - v_cmc)*dyi
    dvdzp = (v_ccp - v_ccc)*dzci_c; dvdzm = (v_ccc - v_ccm)*dzci_m
    uvip = 0.25*(u_ccc + u_cpc)*v_pcc; uvim = 0.25*(u_mcc + u_mpc)*v_mcc
    vvjp = 0.25*(v_ccc + v_cpc)*v_cpc; vvjm = 0.25*(v_ccc + v_cmc)*v_cmc
    wvkp = 0.25*(w_ccc + w_cpc)*v_ccp; wvkm = 0.25*(w_ccm + w_cpm)*v_ccm
    dvdtd_xy = visc*(dvdxp - dvdxm)*dxi + visc*(dvdyp - dvdym)*dyi
    dvdtd_z  = visc*(dvdzp - dvdzm)*dzfi_c
    dvdt     = -(uvip - uvim)*dxi - (vvjp - vvjm)*dyi - (wvkp - wvkm)*dzfi_c

    dwdxp = (w_pcc - w_ccc)*dxi;    dwdxm = (w_ccc - w_mcc)*dxi
    dwdyp = (w_cpc - w_ccc)*dyi;    dwdym = (w_ccc - w_cmc)*dyi
    dwdzp = (w_ccp - w_ccc)*dzfi_p; dwdzm = (w_ccc - w_ccm)*dzfi_c
    uwip = 0.25*(rm*u_ccc + rp*u_ccp)*w_pcc; uwim = 0.25*(rm*u_mcc + rp*u_mcp)*w_mcc
    vwjp = 0.25*(rm*v_ccc + rp*v_ccp)*w_cpc; vwjm = 0.25*(rm*v_cmc + rp*v_cmp)*w_cmc
    wwkp = 0.25*(w_ccc + w_ccp)*w_ccp;       wwkm = 0.25*(w_ccc + w_ccm)*w_ccm
    dwdtd_xy = visc*(dwdxp - dwdxm)*dxi + visc*(dwdyp - dwdym)*dyi
    dwdtd_z  = visc*(dwdzp - dwdzm)*dzci_c
    dwdt     = -(uwip - uwim)*dxi - (vwjp - vwjm)*dyi - (wwkp - wwkm)*dzci_c

    if M === :exp
        du[i, j, k] = dudt + dudtd_xy + dudtd_z
        dv[i, j, k] = dvdt + dvdtd_xy + dvdtd_z
        dw[i, j, k] = dwdt + dwdtd_xy + dwdtd_z
    elseif M === :imp
        du[i, j, k] = dudt; dud[i, j, k] = dudtd_xy + dudtd_z
        dv[i, j, k] = dvdt; dvd[i, j, k] = dvdtd_xy + dvdtd_z
        dw[i, j, k] = dwdt; dwd[i, j, k] = dwdtd_xy + dwdtd_z
    else
        du[i, j, k] = dudt + dudtd_xy; dud[i, j, k] = dudtd_z
        dv[i, j, k] = dvdt + dvdtd_xy; dvd[i, j, k] = dvdtd_z
        dw[i, j, k] = dwdt + dwdtd_xy; dwd[i, j, k] = dwdtd_z
    end
    return
end

# without loop unswitching: buoyancy and the implicit part are added in separate statements
# buoy: nothing or (s, gx, gy, gz, beta) (Boussinesq buoyancy of scalar 1)
Base.@propagate_inbounds function rk_stage!(u, v, w, du, dv, dw, duo, dvo, dwo, dud, dvd, dwd, p,
                                             f1, f2, f12, bfx, bfy, bfz, dxi, dyi, dzci, buoy, ::Val{I}, i, j, k) where I
    u[i, j, k] = u[i, j, k] + f1*du[i, j, k] + f2*duo[i, j, k] + f12*(bfx - dxi*(p[i+1, j, k] - p[i, j, k]))
    v[i, j, k] = v[i, j, k] + f1*dv[i, j, k] + f2*dvo[i, j, k] + f12*(bfy - dyi*(p[i, j+1, k] - p[i, j, k]))
    w[i, j, k] = w[i, j, k] + f1*dw[i, j, k] + f2*dwo[i, j, k] + f12*(bfz - dzci[k]*(p[i, j, k+1] - p[i, j, k]))
    if buoy !== nothing
        s, gx, gy, gz, beta = buoy
        u[i, j, k] = u[i, j, k] - f12*gx*beta*0.5*(s[i+1, j, k] + s[i, j, k])
        v[i, j, k] = v[i, j, k] - f12*gy*beta*0.5*(s[i, j+1, k] + s[i, j, k])
        w[i, j, k] = w[i, j, k] - f12*gz*beta*0.5*(s[i, j, k+1] + s[i, j, k])
    end
    if I
        u[i, j, k] = u[i, j, k] + f12*dud[i, j, k]
        v[i, j, k] = v[i, j, k] + f12*dvd[i, j, k]
        w[i, j, k] = w[i, j, k] + f12*dwd[i, j, k]
    end
    return
end

# right-hand side of the Helmholtz equations, with the bulk forcing
Base.@propagate_inbounds function helmholtz_rhs!(u, v, w, dud, dvd, dwd, f12, fu, fv, fw, i, j, k)
    u[i, j, k] = (u[i, j, k] - 0.5*f12*dud[i, j, k]) + fu
    v[i, j, k] = (v[i, j, k] - 0.5*f12*dvd[i, j, k]) + fv
    w[i, j, k] = (w[i, j, k] - 0.5*f12*dwd[i, j, k]) + fw
    return
end

Base.@propagate_inbounds function divergence!(pp, u, v, w, dti, dtidxi, dtidyi, dzfi, i, j, k)
    pp[i, j, k] = (w[i, j, k] - w[i, j, k-1])*dti*dzfi[k] +
                  (v[i, j, k] - v[i, j-1, k])*dtidyi +
                  (u[i, j, k] - u[i-1, j, k])*dtidxi
    return
end

# velocity also corrected in the halos covered by pp
Base.@propagate_inbounds function project!(u, v, w, pp, fi, fj, dt, dzci, i, j, k)
    nx, ny, nz = size(pp)
    i < nx && (u[i, j, k] = u[i, j, k] - fi*(pp[i+1, j, k] - pp[i, j, k]))
    j < ny && (v[i, j, k] = v[i, j, k] - fj*(pp[i, j+1, k] - pp[i, j, k]))
    k < nz && (w[i, j, k] = w[i, j, k] - dt*dzci[k]*(pp[i, j, k+1] - pp[i, j, k]))
    return
end

Base.@propagate_inbounds function pressure_update!(p, pp, i, j, k)
    p[i, j, k] = p[i, j, k] + pp[i, j, k]
    return
end

Base.@propagate_inbounds function pressure_update_imp!(p, pp, dxi, dyi, dzci, dzfi, alpha, oned, i, j, k)
    lap = 0.0
    if !oned
        lap = lap + (pp[i+1, j, k] - 2*pp[i, j, k] + pp[i-1, j, k])*(dxi^2) +
                    (pp[i, j+1, k] - 2*pp[i, j, k] + pp[i, j-1, k])*(dyi^2)
    end
    lap = lap + ((pp[i, j, k+1] - pp[i, j, k])*dzci[k] - (pp[i, j, k] - pp[i, j, k-1])*dzci[k-1])*dzfi[k]
    p[i, j, k] = p[i, j, k] + pp[i, j, k] + alpha*lap
    return
end

# scalar advection-diffusion, modes as momentum_rhs!
Base.@propagate_inbounds function scalar_rhs!(ds, dsd, u, v, w, s, dxi, dyi, dzci, dzfi, alpha, ::Val{M}, i, j, k) where M
    usim = 0.5*(s[i-1, j, k] + s[i, j, k])*u[i-1, j, k]
    usip = 0.5*(s[i+1, j, k] + s[i, j, k])*u[i, j, k]
    vsjm = 0.5*(s[i, j-1, k] + s[i, j, k])*v[i, j-1, k]
    vsjp = 0.5*(s[i, j+1, k] + s[i, j, k])*v[i, j, k]
    wskm = 0.5*(s[i, j, k-1] + s[i, j, k])*w[i, j, k-1]
    wskp = 0.5*(s[i, j, k+1] + s[i, j, k])*w[i, j, k]
    dsdxp = (s[i+1, j, k] - s[i, j, k])*dxi;     dsdxm = (s[i, j, k] - s[i-1, j, k])*dxi
    dsdyp = (s[i, j+1, k] - s[i, j, k])*dyi;     dsdym = (s[i, j, k] - s[i, j-1, k])*dyi
    dsdzp = (s[i, j, k+1] - s[i, j, k])*dzci[k]; dsdzm = (s[i, j, k] - s[i, j, k-1])*dzci[k-1]
    dsdt = dxi*(-usip + usim) + dyi*(-vsjp + vsjm) + dzfi[k]*(-wskp + wskm)
    d_xy = (dsdxp - dsdxm)*alpha*dxi + (dsdyp - dsdym)*alpha*dyi
    d_z  = (dsdzp - dsdzm)*alpha*dzfi[k]
    if M === :exp
        ds[i, j, k] = dsdt + d_xy + d_z
    elseif M === :imp
        ds[i, j, k] = dsdt; dsd[i, j, k] = d_xy + d_z
    else
        ds[i, j, k] = dsdt + d_xy; dsd[i, j, k] = d_z
    end
    return
end

Base.@propagate_inbounds function scalar_stage!(s, ds, dso, dsd, f1, f2, f12, src, ::Val{I}, i, j, k) where I
    s[i, j, k] = s[i, j, k] + f1*ds[i, j, k] + f2*dso[i, j, k] + f12*src
    I && (s[i, j, k] = s[i, j, k] + f12*dsd[i, j, k])
    return
end

Base.@propagate_inbounds function helmholtz_rhs_scalar!(s, dsd, f12, i, j, k)
    s[i, j, k] = s[i, j, k] - 0.5*f12*dsd[i, j, k]
    return
end

Base.@propagate_inbounds function add_const!(a, c, i, j, k)
    a[i, j, k] = a[i, j, k] + c
    return
end

Base.@propagate_inbounds function add_profile_z!(a, c, prof, i, j, k)
    a[i, j, k] = a[i, j, k] + c*prof[k]
    return
end
