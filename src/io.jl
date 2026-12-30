# MPI-IO of fields: raw column-major global arrays, checkpoints with (time, istep) appended

subarray(sizes, subsizes, starts) =
    (t = MPI.Types.create_subarray(sizes, subsizes, starts, MPI.Datatype(Float64)); MPI.Types.commit!(t); t)

# interior lo:hi (global indices) of A, a local array with one ghost layer, at offset disp (in reals) of fh
function io_field!(fh, A, ng, n, lo, disp, write)
    tg = subarray(ng, n, lo .- 1)
    tl = subarray(size(A), n, (1, 1, 1))
    MPI.File.set_view!(fh, disp*8, MPI.Datatype(Float64), tg)
    write ? MPI.File.write_all(fh, MPI.Buffer(A, 1, tl)) : MPI.File.read_all!(fh, MPI.Buffer(A, 1, tl))
    disp + prod(ng)
end

ismaster(comm) = MPI.Comm_rank(comm) == 0

function truncate_file(fname, comm)
    ismaster(comm) && close(open(fname, "w"))
    MPI.Barrier(comm)
end

# returns whether the file was written completely
function write_field(fname, A, g, time, istep)
    truncate_file(fname, g.comm)
    fh = MPI.File.open(g.comm, fname; write = true, create = true)
    disp = io_field!(fh, A, g.ng, g.n, g.lo, 0, true)
    MPI.File.set_view!(fh, disp*8, MPI.Datatype(Float64), MPI.Datatype(Float64))
    ismaster(g.comm) && MPI.File.write(fh, [time, Float64(istep)])
    close(fh)
    MPI.Barrier(g.comm)
    ok = ismaster(g.comm) ? filesize(fname) == (disp + 2)*8 : true
    MPI.Bcast(ok, 0, g.comm)
end

function read_field!(A, fname, g)
    good = (prod(g.ng) + 2)*8
    isfile(fname) && filesize(fname) == good ||
        error("checkpoint file $fname missing or with incorrect size (expected $good bytes)")
    fh = MPI.File.open(g.comm, fname; read = true)
    disp = io_field!(fh, A, g.ng, g.n, g.lo, 0, false)
    MPI.File.set_view!(fh, disp*8, MPI.Datatype(Float64), MPI.Datatype(Float64))
    info = zeros(2)
    MPI.File.read_at!(fh, 0, info)
    close(fh)
    info[1], round(Int, info[2])
end

# structured subset lo_out:nskip:hi_out of a field (write_subset_mpiio), e.g. a plane or the whole field
function write_subset(fname, A, g, lo_out, hi_out, nskip)
    ng_out = (hi_out .- lo_out) .÷ nskip .+ 1
    lo_sel = zeros(Int, 3); n_sel = zeros(Int, 3); lo_pack = zeros(Int, 3)
    for d in 1:3
        gmin, gmax = max(g.lo[d], lo_out[d]), min(g.hi[d], hi_out[d])
        gmin > gmax && break
        first = lo_out[d] + cld(gmin - lo_out[d], nskip[d])*nskip[d]
        first > gmax && break
        last = lo_out[d] + ((gmax - lo_out[d]) ÷ nskip[d])*nskip[d]
        lo_sel[d] = first; n_sel[d] = (last - first) ÷ nskip[d] + 1; lo_pack[d] = (first - lo_out[d]) ÷ nskip[d] + 1
    end
    has = all(n_sel .> 0)
    ismaster(g.comm) && close(open(fname, "w"))
    MPI.Barrier(g.comm)
    wc = MPI.Comm_split(g.comm, has ? 1 : nothing, 0)
    if has
        r = ntuple(d -> (lo_sel[d] - g.lo[d] + 2):nskip[d]:(lo_sel[d] - g.lo[d] + 2 + (n_sel[d] - 1)*nskip[d]), 3)
        buf = Array(view(A, r...))
        fh = MPI.File.open(wc, fname; write = true, create = true)
        MPI.File.set_view!(fh, 0, MPI.Datatype(Float64), subarray(ng_out, Tuple(n_sel), Tuple(lo_pack) .- 1))
        MPI.File.write_all(fh, buf)
        close(fh)
        MPI.free(wc)
    end
    MPI.Barrier(g.comm)
end

# symlink datadir/alias -> fname, replaced atomically (link_latest)
function link_latest(comm, datadir, fname, alias)
    ismaster(comm) || return
    tmp = joinpath(datadir, alias * ".tmp")
    rm(tmp; force = true)
    try
        symlink(fname, tmp)
        mv(tmp, joinpath(datadir, alias); force = true)
    catch
        println(" WARNING: could not generate the alias ", joinpath(datadir, alias), " to ", fname, ".")
    end
end

function append_row(comm, fname, vals)
    ismaster(comm) || return
    open(fname, "a") do io
        println(io, join((fes(Float64(x)) for x in vals), " "))
    end
end

# output due at the end of a step (is_output_due): a multiple of `period` crossed, or istep a multiple of `interval`;
# at startup (start = true): for a new run only, or istep a multiple of interval
function is_output_due(istep, interval, period, t0, t1; start = false, restart = false)
    if period > 0
        start && return !restart
        tol(k, r) = min(4*eps()*max(1, k)*max(1.0, abs(r)), sqrt(eps()))
        r0, r1 = t0/period, t1/period
        return floor(Int64, r1 + tol(istep, r1)) > floor(Int64, r0 + tol(istep - 1, r0))
    end
    interval > 0 && istep % interval == 0
end
