# Input checks

`check_input` tests the consistency of the setup before the run starts and returns the messages
of all the errors found, so that one run reports every problem at once (the `Sim` constructor joins
them with those of the components and stops). Boundary conditions are stored as pairs of
characters, lower and upper side: `P` periodic, `D` Dirichlet, `N` Neumann. The checks assume one
ghost layer.

The groups below are:

- grid and decomposition: positive sizes, a process grid that fits the grid, at least one cell per
  task along a split or non-periodic direction, and the one-point directions (2D runs) that the
  solvers support;
- stopping criterion: at least one of `stop` given;
- boundary conditions: valid pairs, periodicity matching between velocity and pressure, and for
  each direction a normal-velocity pair compatible with the pressure pair (Dirichlet velocity goes
  with Neumann pressure and the reverse). Pressure, and velocity with implicit diffusion in all
  directions, must have homogeneous values in $x$ and $y$, the directions handled by the transforms;
- forcing: a constant bulk velocity can be imposed only along a periodic direction.

```julia
function check_input(prm, g)
    err = String[]
    chk(ok, msg) = ok || push!(err, msg)
    ng, dims = prm.n, g.dims
    ipt = Tuple(d for d in 1:3 if d != g.pencil_dir)
    cv, cp = prm.ubc, prm.pbc
    pair(c) = c[1]*c[2]
    valid = ("PP", "ND", "DN", "NN", "DD")
    imp, oned = prm.implicit, prm.implicit_z
    # grid and decomposition
    chk(all(ng .>= 1), "n must be positive in every direction.")
    chk(all(1 .<= dims .<= (ng[ipt[1]], ng[ipt[2]])),
        "ranks must fit the cells of the two split directions.")
    ntasks = ntuple(d -> d == g.pencil_dir ? 1 : dims[findfirst(==(d), ipt)], 3)
    chk(all(ng[d] ÷ ntasks[d] >= 1 || (pair(cp[:, d]) == "PP" && ntasks[d] == 1) for d in 1:3),
        "fewer cells per task than halo layers along a split or non-periodic direction.")
    if imp
        ok = true
        for d in 1:2
            ng[d] == 1 || continue
            s = pair(cv[:, d, d])
            ok &= s != "NN"
            oned || (ok &= s in ("PP", "ND"))
        end
        chk(ok, "unsupported one-cell x or y direction for these boundary conditions with implicit diffusion.")
    end
    if ng[3] == 1
        ok = pair(cp[:, 3]) == "PP" ? all(cv[:, 3, :] .== 'P') :
             !imp && (pair(cp[:, 3]) != "NN" || any(cp[:, 1:2] .== 'D'))
        chk(ok, "unsupported one-cell z direction; make z periodic.")
    end
    # stopping criterion
    chk(prm.stop_steps < typemax(Int) || isfinite(prm.stop_time) || isfinite(prm.stop_hours),
        "no stopping criterion: give stop = (t = ...,), (steps = ...,) or (hours = ...,).")
    # boundary conditions
    chk(all(pair(cv[:, d, c]) in valid for d in 1:3, c in 1:3), "velocity boundary conditions not valid (a periodic direction must be periodic on both sides).")
    chk(all(pair(cp[:, d]) in valid for d in 1:3), "pressure boundary conditions not valid.")
    chk(all((cv[ib, d, c] == 'P') == (cp[ib, d] == 'P') for ib in 1:2, d in 1:3, c in 1:3),
        "velocity and pressure must be periodic in the same directions.")
    compat = Dict("PP" => "PP", "ND" => "DN", "DN" => "ND", "DD" => "NN", "NN" => "DD")
    chk(all(get(compat, pair(cv[:, d, d]), "") == pair(cp[:, d]) for d in 1:3),
        "velocity and pressure boundary conditions not compatible (Dirichlet normal velocity goes with Neumann pressure).")
    chk(all(prm.pbc_val[:, 1:2] .== 0), "pressure boundary values in x and y must be zero.")
    imp && !oned && chk(all(prm.ubc_val[:, 1:2, :] .== 0),
                        "velocity boundary values in x and y must be zero with implicit diffusion in all directions.")
    # forcing
    chk(all(!prm.bulk[d] || pair(cp[:, d]) == "PP" for d in 1:3),
        "bulk_velocity can only be imposed along a periodic direction.")
    err
end
```


---
Source: [`src/input_checks.jl`](../../src/input_checks.jl)
