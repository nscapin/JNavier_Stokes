# Input checks

`check_input` tests the consistency of the core input before the run starts and returns the
messages of all the errors found, so that one run reports every problem at once (the `Sim`
constructor joins them with those of the components and stops). Boundary conditions are given as
pairs of characters, lower and upper side: `P` periodic, `D` Dirichlet, `N` Neumann. The checks
assume one ghost layer.

The groups below are:

- grid and decomposition: positive sizes, a process grid that fits the grid, at least one cell per
  task along a split or non-periodic direction, and the one-point directions (2D runs) that the
  solvers support;
- stopping criterion: at least one of `stop_type` set;
- boundary conditions: valid pairs, periodicity matching between velocity and pressure, and for
  each direction a normal-velocity pair compatible with the pressure pair (Dirichlet velocity goes
  with Neumann pressure and the reverse). Pressure, and velocity with implicit diffusion in all
  directions, must have homogeneous values in $x$ and $y$, the directions handled by the transforms;
- forcing: a constant bulk velocity can be imposed only along a periodic direction.

```julia
function check_input(inp, g)
    err = String[]
    chk(ok, msg) = ok || push!(err, msg)
    ng, dims = inp.ng, g.dims
    ipt = Tuple(d for d in 1:3 if d != g.pencil_dir)
    cv, cp = inp.cbcvel, inp.cbcpre
    pair(c) = c[1]*c[2]
    valid = ("PP", "ND", "DN", "NN", "DD")
    imp, oned = inp.is_impdiff, inp.is_impdiff_1d
    # grid and decomposition
    chk(all(ng .>= 1), "ng(:) must be positive in every direction.")
    chk(all(1 .<= dims .<= (ng[ipt[1]], ng[ipt[2]])),
        "1 <= dims(:) <= [ng(1),ng(2)], or [ng(1),ng(3)], or [ng(2),ng(3)] depending on the decomposition.")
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
        chk(ok, "unsupported one-point X/Y direction for the selected implicit velocity BCs.")
    end
    if ng[3] == 1
        ok = pair(cp[:, 3]) == "PP" ? all(cv[:, 3, :] .== 'P') :
             !imp && (pair(cp[:, 3]) != "NN" || any(cp[:, 1:2] .== 'D'))
        chk(ok, "unsupported one-point Z configuration; use periodic BCs for all fields.")
    end
    # stopping criterion
    chk(any(inp.stop_type), "stopping criterion not chosen.")
    # boundary conditions
    chk(all(pair(cv[:, d, c]) in valid for d in 1:3, c in 1:3), "velocity BCs not valid.")
    chk(all(pair(cp[:, d]) in valid for d in 1:3), "pressure BCs not valid.")
    chk(all((cv[ib, d, c] == 'P') == (cp[ib, d] == 'P') for ib in 1:2, d in 1:3, c in 1:3),
        "velocity and scalar periodic BCs must match pressure BCs in every direction.")
    compat = Dict("PP" => "PP", "ND" => "DN", "DN" => "ND", "DD" => "NN", "NN" => "DD")
    chk(all(compat[pair(cv[:, d, d])] == pair(cp[:, d]) for d in 1:3), "velocity and pressure BCs not compatible.")
    chk(all(inp.bcpre[:, 1:2] .== 0), "pressure BCs in directions x and y must be homogeneous (value = 0.).")
    imp && !oned && chk(all(inp.bcvel[:, 1:2, :] .== 0),
                        "velocity BCs with implicit diffusion in directions x and y must be homogeneous (value = 0.).")
    # forcing
    chk(all(!inp.is_forced[d] || pair(cp[:, d]) == "PP" for d in 1:3),
        "Flow cannot be forced in a non-periodic direction; check the BCs and is_forced in `input.nml`.")
    err
end
```


---
Source: [`src/input_checks.jl`](../../src/input_checks.jl)
