# Loaded before a case script: every Sim gets JLArray fields, with scalar indexing forbidden.
import JNavierStokes
using JLArrays, MPI
JLArrays.allowscalar(false)
include(joinpath(@__DIR__, "jlshim.jl"))
import ImplicitGlobalGrid
function ImplicitGlobalGrid.update_halo!(A::JLArray, B::JLArray...)
    h = map(Array, (A, B...)); ImplicitGlobalGrid.update_halo!(h...)
    foreach(copyto!, (A, B...), h); nothing
end
# a function of Main, defined before the case script's `using JNavierStokes`, so it shadows the type
Sim(; kw...) = JNavierStokes.Sim(; mem = JLArray, kw...)
