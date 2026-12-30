# C interface

The solver can be driven from C, Fortran or any language that calls C functions. The driver
initialises MPI, hands over a communicator and advances the run one step at a time; between steps
it reads (or changes) the fields in place, without copies or files.

| C function                  | does                                                     |
|:----------------------------|:---------------------------------------------------------|
| `jns_init(setup, fcomm)`    | runs the setup file, initial condition                   |
| `jns_step()`                | one time step; 1 when the run is over, -1 on error        |
| `jns_time()`, `jns_istep()` | current time and step                                    |
| `jns_field(name, n)`        | pointer to the local array `name`, dimensions into `n`    |
| `jns_finalize()`            | final outputs, releases the run                          |

`setup` is a Julia file whose last value is a `Sim`: a case script without its `run!(sim)` (see
`capi/tgv2d.jl`). `fcomm` is the Fortran handle of the communicator (`MPI_Comm_c2f` in C), or -1 for
`MPI_COMM_WORLD`. Fields are `u`, `v`, `w`, `p` and the scalars `s_001`, `s_002`, ...; each is a
column-major array of `n[0] x n[1] x n[2]` doubles that includes one ghost layer on each side, so
that the interior point $(i, j, k)$ of this task, counted from 1, is at `(i + n[0]*(j + n[1]*k))`.

The C functions are in `capi/libjns.c`: it starts Julia inside the calling program and forwards each
call to the Julia function of the same name with `c_` in place of `jns_`. `capi/driver.c` is an
example. A C driver must be compiled with `-fPIC` (see `capi/Makefile`).

```julia
module CAPI

using MPI
using ..JNavierStokes: Sim, COMM, start!, advance!, finish!, io_vars
import ..JNavierStokes: finalize_global_grid
```

The C functions take no handle, so the run lives in a module-level reference: one run at a time per
process.

```julia
const SIM = Ref{Any}(nothing)
```

## Errors and MPI

A Julia exception cannot cross into C: `guarded` prints it with its backtrace and returns the
failure value `fail` instead.

```julia
function guarded(f, fail)
    try
        f()
    catch e
        showerror(stderr, e, catch_backtrace()); println(stderr)
        fail
    end
end
```

When the driver has already initialised MPI, MPI.jl has not run its own setup; `attach_mpi` runs it
once (or initialises MPI if the driver did not). The communicator arrives as a Fortran integer handle,
which is portable across MPI implementations, and is converted with `MPI_Comm_f2c`.

```julia
const MPI_READY = Ref(false)
function attach_mpi()
    MPI_READY[] && return
    MPI.Initialized() ? MPI.run_init_hooks() : MPI.Init()
    MPI_READY[] = true
end

comm_from_fortran(f) = f < 0 ? MPI.COMM_WORLD :
    MPI.Comm(ccall((:MPI_Comm_f2c, MPI.API.libmpi), MPI.API.MPI_Comm, (Cint,), f))
```

## The functions called from C

`c_init` runs the setup file in a module of its own, with the given communicator as the default of
`Sim`, and runs `start!` (initial condition or checkpoint, startup outputs). Returns 0, or 1 on
error.

```julia
function c_init(setup::Cstring, fcomm::Cint)::Cint
    guarded(1) do
        attach_mpi()
        COMM[] = comm_from_fortran(fcomm)
        sim = try
            Base.include(Module(:Setup), unsafe_string(setup))
        finally
            COMM[] = nothing
        end
        sim isa Sim || error("the setup file must end with a Sim, not $(typeof(sim))")
        start!(sim)
        SIM[] = sim
        Cint(0)
    end
end
```

`c_step` is one call of `advance!`: 0 while the run goes on, 1 when a stopping criterion is met, -1
on error. `c_time` and `c_istep` read the state after the last step.

```julia
c_step()::Cint = guarded(() -> Cint(advance!(SIM[])), Cint(-1))
c_time()::Cdouble = SIM[].time
c_istep()::Cint = SIM[].istep
```

`c_field` looks the name up among the checkpoint fields (`io_vars`: velocity, pressure and the
fields of the components), stores the three local dimensions in `n` and returns the address of the
array, or `NULL` if the name is unknown. The pointer stays valid as long as the run.

```julia
function c_field(name::Cstring, n::Ptr{Cint})::Ptr{Cdouble}
    guarded(Ptr{Cdouble}(C_NULL)) do
        key = unsafe_string(name)
        i = findfirst(v -> first(v) == key, io_vars(SIM[]))
        i === nothing && error("c_field: no field '$key'")
        A = last(io_vars(SIM[])[i])
        foreach(d -> unsafe_store!(n, size(A, d), d), 1:3)
        pointer(A)
    end
end
```

`c_finalize` writes the final outputs and releases the grid, leaving MPI to the driver.

```julia
function c_finalize()::Cint
    guarded(Cint(1)) do
        finish!(SIM[])
        finalize_global_grid(; finalize_MPI = false)
        SIM[] = nothing
        Cint(0)
    end
end
```

Addresses of the functions, for a driver that embeds Julia (`capi/libjns.c`).

```julia
pointers() = [@cfunction(c_init, Cint, (Cstring, Cint)), @cfunction(c_step, Cint, ()),
              @cfunction(c_time, Cdouble, ()), @cfunction(c_istep, Cint, ()),
              @cfunction(c_field, Ptr{Cdouble}, (Cstring, Ptr{Cint})), @cfunction(c_finalize, Cint, ())]

end
```


---
Source: [`src/capi.jl`](../../src/capi.jl)
