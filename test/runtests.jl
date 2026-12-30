# julia --project test/runtests.jl [options] [case ...]
#   runs cases/<case> (default: all) in test/runs/<case>, then its check.jl; exit code 1 if any check fails
#   --regen          rewrite the ref.txt of the regression checks
#   --check-only     skip the runs, check the existing outputs
#   --cores 0-3      cores for mpirun (default 0-3)
#   --report <case>  pack input, check, log, source and environment of a run into test/reports/ for a bug report
using Printf, Dates
include("Checks.jl"); using .Checks

const ROOT = dirname(@__DIR__)
const CASES = joinpath(ROOT, "cases")
const RUNS = joinpath(@__DIR__, "runs")

function opts(args)
    o = Dict{String,Any}("cores" => "0-3", "regen" => false, "check-only" => false, "report" => nothing)
    cases = String[]; i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--regen", "--check-only")
            o[a[3:end]] = true
        elseif a in ("--cores", "--report")
            o[a[3:end]] = args[i += 1]
        else
            push!(cases, a)
        end
        i += 1
    end
    isempty(cases) && (cases = sort!(filter(d -> isfile(joinpath(CASES, d, "check.jl")), readdir(CASES))))
    o, cases
end

function load(case)
    m = Module(Symbol(case))
    Core.eval(m, :(using Main.Checks, Printf))
    Base.include(m, joinpath(CASES, case, "check.jl"))
    m
end

function simulate(case, np, cores)
    dir = joinpath(RUNS, case)
    rm(dir; force = true, recursive = true); mkpath(dir)
    for f in readdir(joinpath(CASES, case))
        f in ("check.jl", "ref.txt") || cp(joinpath(CASES, case, f), joinpath(dir, f))
    end
    script = isfile(joinpath(dir, "run.jl")) ? "run.jl" : joinpath(ROOT, "bin", "jns.jl")
    cmd = `/usr/bin/mpirun --oversubscribe --cpu-set $cores --bind-to core -n $np $(Base.julia_cmd()) --project=$ROOT $script`
    t = time()
    ok = success(pipeline(Cmd(addenv(cmd, "PATH" => "/usr/bin:" * ENV["PATH"]); dir); stdout = joinpath(dir, "log"), stderr = joinpath(dir, "log")))
    ok, time() - t
end

function report(case)
    dir = joinpath(RUNS, case)
    isdir(dir) || error("no run of $case in $RUNS: run it first")
    out = mkpath(joinpath(@__DIR__, "reports"))
    name = "$(case)_$(Dates.format(now(), "yyyymmdd_HHMMSS"))"
    tmp = mkpath(joinpath(out, name))
    for f in readdir(dir)
        f == "data" || cp(joinpath(dir, f), joinpath(tmp, f))
    end
    cp(joinpath(CASES, case, "check.jl"), joinpath(tmp, "check.jl"); force = true)
    for f in ("Project.toml", "Manifest.toml", "LocalPreferences.toml")
        isfile(joinpath(ROOT, f)) && cp(joinpath(ROOT, f), joinpath(tmp, f))
    end
    open(joinpath(tmp, "environment.txt"), "w") do io
        versioninfo(io; verbose = false)
        println(io, "\nmpirun: ", readchomp(ignorestatus(`/usr/bin/mpirun --version`)))
    end
    cp(joinpath(ROOT, "src"), joinpath(tmp, "src"))
    run(Cmd(`tar czf $name.tar.gz $name`; dir = out))
    rm(tmp; recursive = true)
    println(joinpath(out, "$name.tar.gz"))
end

function main(args)
    o, cases = opts(args)
    o["report"] === nothing || return report(o["report"])
    Checks.REGEN[] = o["regen"]
    nfail = 0
    for case in cases
        m = load(case)
        np = isdefined(m, :NP) ? Core.eval(m, :NP) : 1
        ok, dt = o["check-only"] ? (true, 0.0) : simulate(case, np, o["cores"])
        @printf("%-14s np=%d  %6.1f s  %s\n", case, np, dt, ok ? "" : "RUN FAILED (see test/runs/$case/log)")
        Checks.CASE[] = joinpath(CASES, case)
        res = ok ? try
            Core.eval(m, :(check($(joinpath(RUNS, case, "data")))))
        catch e
            [Result("check error: " * sprint(showerror, e), NaN, NaN, NaN, false)]
        end : Result[]
        for r in res
            @printf("    %-4s %-28s %13.6e  ref %13.6e  tol %.1e\n", r.ok ? "ok" : "FAIL", r.name, r.value, r.ref, r.tol)
        end
        pass = ok && !isempty(res) && all(r -> r.ok, res)
        nfail += !pass
    end
    println(nfail == 0 ? "all $(length(cases)) cases pass" : "$nfail of $(length(cases)) cases FAIL")
    nfail == 0
end

main(ARGS) || exit(1)
