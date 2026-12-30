# Restart test: the runs

The run of `input.nml` in `data_cont/`, then the same run split in two halves in `data/`: the first
half with `nstep` halved, the second with `restart = T` and the full `nstep`. The namelist is edited
as text, and each run reads it from an `IOBuffer`. All three runs share one Julia process;
`run_case` releases the grid after each, but not MPI.

```julia
using JNavierStokes
src = read("input.nml", String)
n = parse(Int, match(r"nstep\s*=\s*(\d+)", src)[1])
# replaces the value of key k in the namelist text s
set(s, k, v) = replace(s, Regex("\\b$k\\s*=\\s*[^,\\n]+") => "$k = $v")
foreach(mkpath, ("data", "data_cont"))
run_case(IOBuffer(src); datadir = "data_cont")
run_case(IOBuffer(set(src, "nstep", n ÷ 2)))
run_case(IOBuffer(set(set(src, "restart", "T"), "nstep", n)))
```


---
Source: [`cases/restart/run.jl`](../../../cases/restart/run.jl)
