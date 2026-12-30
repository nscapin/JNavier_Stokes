# Input/output of fields

Fields are written with collective MPI-IO as raw global arrays, column-major, without ghost
layers and without a header, so that any program can read them knowing only the grid size. A
checkpoint file holds one field followed by a two-number trailer, the time and the step (stored as a
`Float64`): for a grid of $N_x \times N_y \times N_z$ cells the file is $(N_x N_y N_z + 2) \times 8$
bytes. The same layout is read back on restart, which can therefore use a different number of tasks.

The file also has the helpers for the checkpoint rotation (the "latest" symlink), the text logs and
the scheduling of outputs.
## MPI-IO of a field

An MPI subarray type describes where the interior of the local array sits in the global array (the
file view) and which part of the local array, with its ghost layer, is written (the memory type).

```julia
subarray(sizes, subsizes, starts) =
    (t = MPI.Types.create_subarray(sizes, subsizes, starts, MPI.Datatype(Float64)); MPI.Types.commit!(t); t)
```

Reads or writes the interior `lo:hi` (global indices) of the local array `A` at offset `disp` (counted
in `Float64` values) of the open file `fh`. Returns the offset just after the field, so that several
fields, or the trailer, can follow.

```julia
function io_field!(fh, A, ng, n, lo, disp, write)
    tg = subarray(ng, n, lo .- 1)
    tl = subarray(size(A), n, (1, 1, 1))
    MPI.File.set_view!(fh, disp*8, MPI.Datatype(Float64), tg)
    write ? MPI.File.write_all(fh, MPI.Buffer(A, 1, tl)) : MPI.File.read_all!(fh, MPI.Buffer(A, 1, tl))
    disp + prod(ng)
end

ismaster(comm) = MPI.Comm_rank(comm) == 0
```

MPI-IO does not shorten an existing file, so a file is emptied before it is rewritten.

```julia
function truncate_file(fname, comm)
    ismaster(comm) && close(open(fname, "w"))
    MPI.Barrier(comm)
end
```

## Checkpoint files

`write_field` writes the field and the trailer, then checks the file size. The result is broadcast
so that all tasks agree on whether the checkpoint can replace the previous one (see
`save_checkpoint!` in `sim.jl`). A write that stops short (a full disk, for instance) thus leaves the
previous checkpoint in place.

```julia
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
```

`read_field!` fills the interior of `A` and returns `(time, istep)` from the trailer. A file of the
wrong size (another grid, or a truncated write) is an error.

```julia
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
```

## Subsets of a field

Slices and 3D outputs write the points `lo_out:nskip:hi_out` of the global grid. Each task finds the
points of the subset that fall in its own block (the first and last multiple of `nskip` from `lo_out`
inside `lo:hi`) and their position in the packed output array. Only the tasks that hold points take
part in the collective write, through a sub-communicator.

```julia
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
```

## Latest checkpoint and text logs

When checkpoints have numbered names (by step, or rotating over the `keep` slots of `checkpoint`),
`fld_<name>.bin` is a symlink to the latest complete set, which is what a restart reads. The link is
created under a temporary name and moved over the old one, so a run killed at that moment never
leaves a missing or dangling `fld_<name>.bin`. If the file system does not allow symlinks, a warning
is printed and the run goes on.

```julia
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
```

One line of numbers appended to a text log (`time.out`, `forcing.out`, ...), in the fixed `fes` format
of `utils.jl`.

```julia
function append_row(comm, fname, vals)
    ismaster(comm) || return
    open(fname, "a") do io
        println(io, join((fes(Float64(x)) for x in vals), " "))
    end
end
```

## When an output is due

An output has an interval in steps and a period in time; a positive period takes precedence. With a
period $T$, the output is due at the end of the step from $t_0$ to $t_1$ if a multiple of $T$ was
crossed, $\lfloor t_1/T \rfloor > \lfloor t_0/T \rfloor$. A small tolerance, growing with the number
of steps taken to account for the round-off accumulated in the time, keeps an output that should fall
exactly on $t_1$ from slipping to the next step. At startup an output with a period is written only
for a new run, so that a restart does not repeat the last output of the previous run.

```julia
function output_due(istep, interval, period, t0, t1; start = false, restart = false)
    if period > 0
        start && return !restart
        tol(k, r) = min(4*eps()*max(1, k)*max(1.0, abs(r)), sqrt(eps()))
        r0, r1 = t0/period, t1/period
        return floor(Int64, r1 + tol(istep, r1)) > floor(Int64, r0 + tol(istep - 1, r0))
    end
    interval > 0 && istep % interval == 0
end
```


---
Source: [`src/io.jl`](../../src/io.jl)
