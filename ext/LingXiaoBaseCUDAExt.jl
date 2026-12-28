module LingXiaoBaseCUDAExt

using CUDA: AnyCuArray, CuArray, CUDA, CUDABackend
using LingXiaoBase: LingXiaoBase
import LingXiaoBase:
    _is_cuda_array,
    device_kind,
    device_workspace,
    pinned_buffer,
    stage_to_host!,
    sync_array_stream!,
    sync_backend

@inline _is_cuda_array(::CuArray) = true

"""
    device_workspace(::CUDABackend, ::Type{T}, dims...) -> CuArray

Allocate a zero-initialized `CuArray` workspace buffer on the active CUDA device.
"""
device_workspace(::CUDABackend, ::Type{T}, dims::Integer...) where {T} = CUDA.zeros(T, dims...)
@inline device_workspace(::CUDABackend, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = CUDA.zeros(T, Int.(dims)...)

"""
    pinned_buffer(::CUDABackend, ::Type{T}, dims...) -> Array

Allocate page-locked host memory (`CUDA.pin`) for asynchronous host-device staging.
"""
pinned_buffer(::CUDABackend, ::Type{T}, dims::Integer...) where {T} = CUDA.pin(zeros(T, dims...))
@inline pinned_buffer(::CUDABackend, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = CUDA.pin(zeros(T, Int.(dims)))

"""
    stage_to_host!(dst, src::AnyCuArray)

Copy device array `src` into host buffer `dst` and synchronize the CUDA stream before
returning `dst`.
"""
function stage_to_host!(dst::AbstractArray, src::AnyCuArray)
    copyto!(dst, src)
    CUDA.synchronize()
    return dst
end

"""
    sync_array_stream!(A::AnyCuArray)

Block until all queued CUDA operations on the active stream have completed.
"""
function sync_array_stream!(::AnyCuArray)
    CUDA.synchronize()
    return nothing
end

"""
    sync_backend(::CUDABackend)

Block until all queued CUDA kernels and transfers on the active device have completed.
"""
sync_backend(::CUDABackend) = CUDA.synchronize()

"""
    device_kind(::CUDABackend) -> String

Return a human-readable identifier for the active CUDA device.
"""
device_kind(::CUDABackend) =
    CUDA.functional() ? "CUDA ($(CUDA.name(CUDA.device())))" : "CUDA (unavailable)"

function __init__()
    LingXiaoBase._CUDA_BACKEND_FN[] = CUDA.CUDABackend
    LingXiaoBase._CUDA_NDEVICES_FN[] = () -> (CUDA.functional() ? Int(CUDA.ndevices()) : 0)
    LingXiaoBase._CUDA_SET_DEVICE_FN[] = (id::Int) -> (CUDA.device!(id); Int(CUDA.deviceid(CUDA.device())))
    return nothing
end

end # module LingXiaoBaseCUDAExt
