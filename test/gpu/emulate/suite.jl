# GPU emulation on the CPU: every example with fields as JLArrays (scalar indexing forbidden, host arrays
# refused in kernels), then its check.jl. Needs loops = "kernelabstractions" in this folder's
# LocalPreferences.toml (and the MPIPreferences of the machine).
#   julia --project=test/gpu/emulate test/gpu/emulate/suite.jl [case ...]
const ROOT = joinpath(@__DIR__, "..", "..", "..")
const CASES = joinpath(ROOT, "examples")
include(joinpath(ROOT, "test", "Checks.jl")); using .Checks, Printf
cases = isempty(ARGS) ? sort!(filter(d -> isfile(joinpath(CASES, d, "check.jl")), readdir(CASES))) : ARGS
for case in cases
    m = Module(Symbol(case)); Core.eval(m, :(using Main.Checks, Printf))
    Base.include(m, joinpath(CASES, case, "check.jl"))
    np = isdefined(m, :NP) ? Core.eval(m, :NP) : 1
    dir = joinpath(ROOT, "test", "runs", "emulate", case); rm(dir; force = true, recursive = true); mkpath(dir)
    for f in readdir(joinpath(CASES, case))
        f in ("check.jl", "ref.txt") || cp(joinpath(CASES, case, f), joinpath(dir, f))
    end
    write(joinpath(dir, "emul_$case.jl"), "include(\"$(joinpath(@__DIR__, "prelude.jl"))\")\ninclude(\"$case.jl\")\n")
    cmd = `/usr/bin/mpirun --oversubscribe --cpu-set 4-7 --bind-to none -n $np $(Base.julia_cmd()) --project=$(@__DIR__) emul_$case.jl`
    t = time()
    ok = success(pipeline(Cmd(addenv(cmd, "PATH" => "/usr/bin:" * ENV["PATH"]); dir); stdout = joinpath(dir, "log"), stderr = joinpath(dir, "log")))
    @printf("%-14s np=%d  %6.1f s  %s\n", case, np, time() - t, ok ? "" : "RUN FAILED")
    ok || continue
    Checks.CASE[] = joinpath(CASES, case)
    res = try Core.eval(m, :(check($(joinpath(dir, "data"))))) catch e
        [Result("check error: " * first(sprint(showerror, e), 200), NaN, NaN, NaN, false)] end
    for r in res
        @printf("    %-4s %-28s %13.6e  ref %13.6e  tol %.1e\n", r.ok ? "ok" : "FAIL", r.name, r.value, r.ref, r.tol)
    end
end
