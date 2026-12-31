# Largest difference of the final checkpoints of two runs, relative to the field's largest value.
#   julia test/gpu/compare.jl <refdir> <dir>
ref, dir = ARGS
for f in ("u", "v", "w", "p")
    a, b = (reinterpret(Float64, read(joinpath(d, "fld_$f.bin")))[1:end-2] for d in (ref, dir))
    t = reinterpret(Float64, read(joinpath(dir, "fld_$f.bin")))[end-1:end]
    println(rpad(basename(dir), 16), " ", f, "  max|diff|/max|ref| = ", maximum(abs, a .- b)/max(maximum(abs, a), eps()),
            "   (t = ", t[1], ", step ", Int(t[2]), ")")
end
