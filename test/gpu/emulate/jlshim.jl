# PencilArrays' GPU transposes view their buffers with `unsafe_wrap(typeof_array(x), ptr, dims)`,
# which JLArrays does not define (CUDA does): wrap the memory without copying.
function Base.unsafe_wrap(::Type{JLArray}, p::Ptr{T}, dims::Union{Integer,Dims}; own = false) where {T}
    d = dims isa Integer ? (Int(dims),) : dims
    buf = unsafe_wrap(Array, Ptr{UInt8}(p), prod(d)*sizeof(T))
    JLArray{T,length(d)}(JLArrays.GPUArrays.DataRef(_ -> nothing, buf), d)
end
# MPI on device buffers (CUDA-aware MPI on a real GPU): hand MPI the memory of the JLArray.
import MPI
MPI.Buffer(a::JLArray{T}) where {T} = MPI.Buffer(unsafe_wrap(Array, pointer(a), size(a)))
# CUDA refuses a host Array captured in a kernel; JLArrays (kernels on POCL) would accept it. Refuse it
# here too, so that the emulation catches what a real GPU rejects.
import JLArrays: Adapt
Adapt.adapt_storage(::JLArrays.Adaptor, a::Array) =
    error("host Array $(summary(a)) captured in a kernel: it must be a device array")
