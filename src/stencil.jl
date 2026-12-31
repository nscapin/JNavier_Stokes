# # Iterators and stencil operators
#
# All the kernels of the solver are written with a few macros in the style of Basilisk, so that a
# loop over the grid reads like the formula it implements. The fields are plain 3D arrays with one
# ghost layer, so the array index is the grid index plus one, and `I = CartesianIndex(i, j, k)` is the
# current cell. Fields with several components are `NamedTuple`s, `u = (x = u1, y = u2, z = u3)`,
# which lets a body written for `u.x` be rotated into the `y` and `z` versions.
#
# The grid is staggered (MAC): `u.x[I]` sits on the face between the cells `I` and `I + e_x`, and
# similarly for `u.y`, `u.z`; pressure and scalars sit at the cell centres. The spacing is uniform in
# $x$ and $y$ and stretched in $z$.
#
# The iterators:
#
# - `@foreach r body`: `body` for every cell of the range `r = (ri, rj, rk)`.
# - `@foreach x|y r body`: only the loops along the listed directions; the other index (here `k`)
#   must come from the enclosing scope, and `I` is not defined.
# - `@foreach reduction(+:s) r body`: serial loop in the fixed order `k, j, i`, so that a sum does
#   not depend on the number of threads. `+`, `max` and `min` are the operators; several
#   `reduction` options may be given.
# - `@foreach inner r body`: plain loops, no threads; used for a `@foreach` nested in the body of
#   another, which runs inside the kernel of the outer one.
# - `@foreach host r body`: threaded loops on the CPU whatever the backend, for setup work on host
#   arrays (initial fields are built on the host and copied to the fields once).
# - `@foreach_dimension body`: `body` three times, for `x`, then `y`, then `z`. Identifiers ending
#   in `_x` and properties `.x` are rotated $x \to y \to z \to x$.
# - `@foreach_dimension x|y body`: only the `x` and `y` copies (the body is always written for `x`).
# - `@foreach_face [x|y] r body`: `@foreach` with `@foreach_dimension` inside, to update all the face
#   components in one pass over the grid.
# - `foreach_boundary(f, g)`: calls `f(d, side)` for each physical boundary owned by this MPI task,
#   with `side = 1` for the lower and `side = 2` for the upper boundary.
#
# The `x` loop is the innermost one and is vectorized; threads are spread over the outermost of
# the `y`, `z` loops. `e_x`, `e_y`, `e_z` are the unit offsets, so `u.x[I + e_x]` is the next
# `x` face along $x$, and `dim_x` is the integer direction that rotates with them.

const e_x = CartesianIndex(1, 0, 0)
const e_y = CartesianIndex(0, 1, 0)
const e_z = CartesianIndex(0, 0, 1)
const unit = (e_x, e_y, e_z)
const dim_x, dim_y, dim_z = 1, 2, 3

const XYZ = (:x, :y, :z)
const ROT = Dict(:x => :y, :y => :z, :z => :x)

# ## Rotation of expressions
#
# `rotate(ex, n)` applies the cyclic permutation $x \to y \to z$ `n` times to the expression `ex`.
# A symbol is renamed when it has at least three characters and ends in `_x`, `_y` or `_z`
# (`a_x`, `e_x`, `dim_x`); a property access `A.x` has its property renamed and its object rotated
# in turn, so `u.x[I + e_x]` becomes `u.y[I + e_y]`. Quoted symbols are left alone.

rotate(ex, n) = n == 0 ? ex : rotate(rotate1(ex), n - 1)
rotate1(s::Symbol) = (t = string(s); length(t) > 2 && t[end-1] == '_' && haskey(ROT, Symbol(t[end])) ?
                      Symbol(t[1:end-1], ROT[Symbol(t[end])]) : s)
rotate1(q::QuoteNode) = q
function rotate1(ex::Expr)
    ex.head === :. && ex.args[2] isa QuoteNode && haskey(ROT, ex.args[2].value) &&
        return Expr(:., rotate1(ex.args[1]), QuoteNode(ROT[ex.args[2].value]))
    Expr(ex.head, map(rotate1, ex.args)...)
end
rotate1(x) = x

# The options of the macros: `directions` turns `x`, `y`, `z` or a combination such as `x|y|z`
# into the set of listed directions, and returns `nothing` for anything else, which is how an
# option is told apart from the range argument. `isreduction` recognizes `reduction(...)`; the
# operator and variable inside are not used, the option only makes the loop serial.

directions(s::Symbol) = s in XYZ ? Set([s]) : nothing
function directions(ex::Expr)
    ex.head === :call && ex.args[1] === :| || return nothing
    a, b = directions(ex.args[2]), directions(ex.args[3])
    a === nothing || b === nothing ? nothing : a ∪ b
end
directions(x) = nothing

isreduction(ex) = ex isa Expr && ex.head === :call && ex.args[1] === :reduction
# `reduction(op:s)` gives `(op, s)`; `+:s` parses as `+(:s)`, the other operators as `op:s`.
function reduction_var(ex)
    c = ex.args[2]
    c.args[1] === :(:) ? (c.args[2], c.args[3]) : (c.args[1], c.args[2].value)
end

# ## Backends
#
# How `@foreach` runs its loops is chosen once, with a package preference:
#
# ```julia
# using Preferences, JNavierStokes
# set_preferences!(JNavierStokes, "loops" => "kernelabstractions")   # default "threads"
# ```
#
# With `"threads"` the loops are plain Julia loops, threaded over the outer index and vectorized
# along `x`. With `"kernelabstractions"` the body becomes a function of the indices,
# `(i, j, k) -> body`, and a KernelAbstractions kernel calls it once per cell on the device held in
# `DEVICE`. The three kernels below serve every body: each work item reads its
# index, takes the cell from the ranges and calls the body. A kernel cannot launch another one, so
# a `@foreach` nested in the body runs as plain loops (`inner`). Reductions stay serial loops in both
# modes, so that their sums keep a fixed order.

const LOOPS = @load_preference("loops", "threads")
LOOPS in ("threads", "kernelabstractions") ||
    error("the loops preference must be \"threads\" or \"kernelabstractions\", not \"$LOOPS\"")
const DEVICE = Ref{Any}(KA.CPU())

@kernel function cells1!(f, ri)
    a = @index(Global)
    @inbounds f(ri[a])
end
@kernel function cells2!(f, ri, rj)
    a, b = @index(Global, NTuple)
    @inbounds f(ri[a], rj[b])
end
@kernel function cells3!(f, ri, rj, rk)
    a, b, c = @index(Global, NTuple)
    @inbounds f(ri[a], rj[b], rk[c])
end

function launch(f, rs...)
    any(isempty, rs) && return nothing
    dev = DEVICE[]
    (cells1!, cells2!, cells3!)[length(rs)](dev)(f, rs...; ndrange = map(length, rs))
    KA.synchronize(dev)
    nothing
end

# With kernels, a reduction runs in two passes. A kernel over the rows $(j, k)$ runs the body
# serially along `i`, each reduction variable starting from the neutral element of its operator,
# and stores the row result in a small array; the row results are then combined on the host,
# together with the value the variable had before the loop. The order is fixed, so
# the result does not depend on the device or the number of threads, but the grouping differs
# from the serial loop of the `"threads"` mode (round-off).

neutral(op) = op === :+ ? 0.0 : op === :max ? -Inf : op === :min ? Inf :
    error("@foreach reduction: operator must be +, max or min, not $op")

function launch_rows(f, ri, rj, rk, nvar)
    parts = ntuple(_ -> KA.allocate(DEVICE[], Float64, length(rj), length(rk)), nvar)
    launch((j, k) -> f(j, k, parts), rj, rk)
    map(Array, parts)
end

# ## Memory
#
# Where the fields live is set once, by the array type `mem` given to `Sim` (`Array`, `CuArray`,
# ...), and nothing else in the code depends on it. Fields are allocated with `zerofield`, small
# arrays read by the kernels (grid spacings, coefficients) are moved with `device`, and the few
# libraries that need host memory (MPI-IO, FFTW) reach it through `host(A)` and `host!(f, A)`: the
# array itself on the CPU, a host copy on a GPU. `host!` runs `f` on the copy (or on `h`, a host
# buffer kept by the caller) and copies the result back.
#
# `set_memory!` only records the array type; the kernels' backend is taken by `set_device!` from a
# first field, after the grid setup, where each MPI task has already been given its own GPU.

const MEM = Ref{Any}(Array)

set_memory!(mem) = (MEM[] = mem; nothing)
set_device!() = (DEVICE[] = KA.get_backend(zerofield((1, 1, 1))); nothing)

zerofield(sz) = fill!(MEM[]{Float64}(undef, sz), 0.0)
device(x) = Adapt.adapt(MEM[], x)
host(A::Array) = A
host(A) = Array(A)

function host!(f, A, h = host(A))
    h === A || copyto!(h, A)
    f(h)
    h === A || copyto!(A, h)
    A
end

# `inner_loops` adds the `inner` option to every `@foreach` (and `@foreach_face`) nested in a body.

function inner_loops(ex)
    ex isa Expr || return ex
    if ex.head === :macrocall && ex.args[1] === Symbol("@foreach")
        return Expr(:macrocall, ex.args[1], ex.args[2], :inner, map(inner_loops, ex.args[3:end])...)
    elseif ex.head === :macrocall && ex.args[1] === Symbol("@foreach_face")
        a = ex.args[3:end]
        return Expr(:macrocall, Symbol("@foreach"), ex.args[2], :inner, a[end-1],
                    Expr(:macrocall, Symbol("@foreach_dimension"), ex.args[2], a[1:end-2]..., inner_loops(a[end])))
    end
    Expr(ex.head, map(inner_loops, ex.args)...)
end

# ## The macros
#
# `@foreach_dimension` pastes the rotated copies of its body one after the other, in the order
# $x, y, z$. Since the copies are sequential statements, a body that only reads in the first copies
# and writes in a later `@foreach_dimension` block (as in `momentum_rhs!`) sees the old values of
# every component.

macro foreach_dimension(args...)
    dirs = length(args) == 2 ? directions(args[1]) : Set(XYZ)
    dirs === nothing && error("@foreach_dimension: directions must be x, y, z or a combination such as x|y")
    esc(Expr(:block, (rotate(args[end], n - 1) for (n, a) in enumerate(XYZ) if a in dirs)...))
end

# `@foreach` builds the loop nest from the inside out, with `k` outermost and `i` innermost, the
# memory order of Julia arrays. The innermost `i` loop gets `@simd ivdep`, which tells the compiler
# that iterations are independent; this holds for the kernels here because no iteration of the
# `i` loop reads what another one writes. In serial mode (`reduction`) the innermost loop is a plain loop, so the
# order of the floating point sums is fixed, and no threads are used. Otherwise the outermost loop
# is threaded, unless it is the `i` loop itself. The ranges are bound to `_ri, _rj, _rk` once, so
# `r` is evaluated a single time, and the macro returns `nothing`.

macro foreach(args...)
    r, body, dirs, serial, inner, host = args[end-1], args[end], Set(XYZ), false, false, false
    for o in args[1:end-2]
        if isreduction(o)
            serial = true
        elseif o === :inner
            inner = true
        elseif o === :host
            host = true
        elseif (d = directions(o)) !== nothing
            dirs = d
        else
            error("@foreach: unknown option $o")
        end
    end
    loops = [(v, rg) for (v, rg, a) in ((:k, :_rk, :z), (:j, :_rj, :y), (:i, :_ri, :x)) if a in dirs]
    if LOOPS == "kernelabstractions" && serial && !(inner || host)
        dirs == Set(XYZ) || error("@foreach reduction: kernels need all three directions")
        red = [reduction_var(o) for o in args[1:end-2] if isreduction(o)]
        body = inner_loops(body)
        vars = last.(red)
        stores = [:(_parts[$q][j - first(_rj) + 1, k - first(_rk) + 1] = $v) for (q, v) in enumerate(vars)]
        rows = Expr(:let, Expr(:block, (:($v = $(neutral(op))) for (op, v) in red)...),
                    Expr(:block, :(for i in _ri
                                       I = CartesianIndex(i, j, k)
                                       $body
                                   end), stores...))
        comb = [op === :+ ? :($v = $v + sum(_res[$q])) :
                op === :max ? :($v = max($v, maximum(_res[$q]))) : :($v = min($v, minimum(_res[$q])))
                for (q, (op, v)) in enumerate(red)]
        return esc(quote
            let (_ri, _rj, _rk) = $r
                _res = $launch_rows((j, k, _parts) -> begin $rows end, _ri, _rj, _rk, $(length(red)))
                $(comb...)
            end
            nothing
        end)
    end
    if LOOPS == "kernelabstractions" && !(serial || inner || host)
        body = inner_loops(body)
        f = length(dirs) == 3 ? :(I = CartesianIndex(i, j, k); $body) : body
        vs, rgs = first.(reverse(loops)), last.(reverse(loops))
        return esc(quote
            let (_ri, _rj, _rk) = $r
                $launch(($(vs...),) -> begin $f end, $(rgs...))
            end
            nothing
        end)
    end
    host && (body = inner_loops(body))
    ex = length(dirs) == 3 ? :(I = CartesianIndex(i, j, k); $body) : body
    for (n, (v, rg)) in enumerate(reverse(loops))
        ex = n > 1 ? :(for $v in $rg; $ex; end) :
             v === :i && !serial ? :(@inbounds @simd ivdep for i in $rg; $ex; end) :
                                   :(for $v in $rg; @inbounds begin $ex end; end)
    end
    serial || inner || loops[1][1] === :i || (ex = :(Threads.@threads $ex))
    esc(quote
        let (_ri, _rj, _rk) = $r
            $ex
        end
        nothing
    end)
end

# `@foreach_face` is a shorthand: the direction options are passed to `@foreach_dimension` (they
# select the face components), not to the loops, which always cover the full range `r`.

macro foreach_face(args...)
    esc(:(@foreach $(args[end-1]) @foreach_dimension $(args[1:end-2]...) $(args[end])))
end

# `g.edge[side, d]` is true when this task touches the physical boundary `side` along `d`.
# `lower = false` skips all the lower boundaries.

function foreach_boundary(f, g; lower = true, dirs = 1:3)
    for d in dirs, side in 1:2
        g.edge[side, d] && (side == 2 || lower) && f(d, side)
    end
end

# ## Differences and averages
#
# Forward and backward differences and the two-point average along the offset `e`:
#
# $$
# \delta^+ A_I = A_{I+e} - A_I, \qquad \delta^- A_I = A_I - A_{I-e}, \qquad \bar A_I = \tfrac12 (A_I + A_{I+e}).
# $$
#
# On the staggered grid, $\delta^+$ of a centred field lands on the face `I`, and $\delta^-$ of a
# face field lands on the cell `I`.

Base.@propagate_inbounds dfw(A, I, e) = A[I + e] - A[I]
Base.@propagate_inbounds dbw(A, I, e) = A[I] - A[I - e]
Base.@propagate_inbounds avg(A, I, e) = 0.5*(A[I] + A[I + e])

# ## Metric
#
# The operators divide by the local spacing through its inverse. Along $d$, `hc(m, d, I)` is
# $1/\Delta^c$, with $\Delta^c$ the distance between the centres `I` and `I + e_d` (the width of
# the control volume around the face `I`), and `hf(m, d, I)` is $1/\Delta^f$, with $\Delta^f$ the
# width of the cell `I`. Both are constants along $x$ and $y$ and depend on `k` along $z$.
#
# A quantity known at the cell levels $k$ and $k+1$ is brought to the $z$ face $k$ with the weights
# $w^-_k = \Delta z^f_k / \Delta z^c_k$ and $w^+_k = \Delta z^f_{k+1} / \Delta z^c_k$, so that
# $\tfrac12 (w^- a_k + w^+ a_{k+1})$ is the average weighted by the cell thicknesses (on a uniform
# grid both weights are 1 and this is the plain average). Along $x$ and $y$ the weights are 1.

struct Metric{V}
    hx::Float64; hy::Float64; hzc::V; hzf::V; wzm::V; wzp::V
end
Metric(g) = Metric(g.hl[1], g.hl[2], g.hzc, g.hzf, g.wzm, g.wzp)
Adapt.@adapt_structure Metric
Base.@propagate_inbounds hc(m, d, I) = d == 1 ? m.hx : d == 2 ? m.hy : m.hzc[I[3]]
Base.@propagate_inbounds hf(m, d, I) = d == 1 ? m.hx : d == 2 ? m.hy : m.hzf[I[3]]
Base.@propagate_inbounds wm(m, d, I) = d == 3 ? m.wzm[I[3]] : 1.0
Base.@propagate_inbounds wp(m, d, I) = d == 3 ? m.wzp[I[3]] : 1.0

# ## Diffusion
#
# $\nu\, \partial^2 A / \partial x_d^2$ as a difference of fluxes. For a field on the faces normal
# to $d$ (`stag = true`) the fluxes are taken at the two neighbouring cell centres and the
# difference is divided by the face-to-face distance:
#
# $$
# \nu \left( \frac{A_{I+e} - A_I}{\Delta^f_{I+e}} - \frac{A_I - A_{I-e}}{\Delta^f_I} \right) \frac{1}{\Delta^c_I}.
# $$
#
# For a field at the cell centres along $d$ (scalars, pressure, and the tangential velocity
# components) the roles of $\Delta^c$ and $\Delta^f$ are swapped.

Base.@propagate_inbounds function diffusion(A, m, I, d, stag, nu)
    e = unit[d]
    stag ? nu*(dfw(A, I, e)*hf(m, d, I + e) - dbw(A, I, e)*hf(m, d, I))*hc(m, d, I) :
           nu*(dfw(A, I, e)*hc(m, d, I) - dbw(A, I, e)*hc(m, d, I - e))*hf(m, d, I)
end

# ## Advection
#
# $\partial (u_d u_c) / \partial x_d$ at the face of the component $c$. The transporting velocity
# $u_d$ is averaged to the edge (or, for $d = c$, to the cell centre) between the face `I` and its
# neighbour along $d$, with the $z$ weights when $c = 3$, and multiplies the neighbouring value of
# $u_c$ only:
#
# $$
# \frac{1}{\Delta_d} \left( \tfrac12 \bar u_d^{\,+}\, u_{c,I+e_d} - \tfrac12 \bar u_d^{\,-}\, u_{c,I-e_d} \right).
# $$
#
# The divergence form would use $\tfrac12 (u_{c,I} + u_{c,I \pm e_d})$ instead of
# $\tfrac12 u_{c,I \pm e_d}$. Summed over $d$, the dropped part is $\tfrac12 u_{c,I}$ times the
# average of the discrete divergence of the two cells sharing the face (exactly so on a uniform
# grid), so the two forms agree for a divergence-free velocity field.

Base.@propagate_inbounds function advection(u, m, I, c, d)
    ec, ed, uc = unit[c], unit[d], u[c]
    c == d && return (0.25*(uc[I] + uc[I+ec])*uc[I+ec] - 0.25*(uc[I] + uc[I-ec])*uc[I-ec])*hc(m, c, I)
    ud, a, b = u[d], wm(m, c, I), wp(m, c, I)
    (0.25*(a*ud[I] + b*ud[I+ec])*uc[I+ed] - 0.25*(a*ud[I-ed] + b*ud[I-ed+ec])*uc[I-ed])*hf(m, d, I)
end

# For a cell-centred scalar the term is $-\partial (u_d s) / \partial x_d$, in divergence form with
# $s$ averaged to the faces. Note the sign: this returns the right-hand side contribution.

Base.@propagate_inbounds function advection_cell(s, u, m, I, d)
    e = unit[d]
    hf(m, d, I)*(-0.5*(s[I+e] + s[I])*u[d][I] + 0.5*(s[I-e] + s[I])*u[d][I-e])
end

# ## Divergence
#
# $\nabla \cdot \mathbf u$ in the cell `I`, from the face values: $\sum_d (u_{d,I} - u_{d,I-e_d}) / \Delta^f_d$.

Base.@propagate_inbounds function divergence(u, m, I)
    d = 0.0
    @foreach_dimension d += dbw(u.x, I, e_x)*hf(m, dim_x, I)
    d
end
