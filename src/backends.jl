# ==============================================================================
# Backend-agnostic workspace allocation, host staging, and synchronization
# ==============================================================================

const _STAGE_SYNC_FN = Ref{Any}(nothing)
const _CUDA_BACKEND_FN = Ref{Any}(nothing)
const _CUDA_NDEVICES_FN = Ref{Any}(nothing)
const _CUDA_SET_DEVICE_FN = Ref{Any}(nothing)
const _AMREX_GPU_DEVICE_FN = Ref{Any}(nothing)

@inline _is_cuda_array(::AbstractArray) = false
@inline _is_cuda_array(A::SubArray) = _is_cuda_array(parent(A))
@inline _is_cuda_array(A::Base.ReshapedArray) = _is_cuda_array(parent(A))
@inline _is_cuda_array(A::Base.ReinterpretArray) = _is_cuda_array(parent(A))
@inline _is_cuda_array(A::PermutedDimsArray) = _is_cuda_array(parent(A))

@inline _is_device_contiguous(A::AbstractArray) =
    !_is_host_array(A) && (A isa DenseArray || A isa Base.FastContiguousSubArray)

"""
    device_workspace(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a zero-initialized reusable workspace array on `backend`. Host/CPU backends return
`zeros(T, dims...)`; GPU backends are extended by `LingXiaoBaseKAExt` and
`LingXiaoBaseCUDAExt`.
"""
device_workspace(::Nothing, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)
@inline device_workspace(::Nothing, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = zeros(T, Int.(dims))

"""
    allocate_backend(backend, ::Type{T}, dims...) -> AbstractArray

Allocate an uninitialized buffer of element type `T` and shape `dims` on `backend`.
Extended for `KernelAbstractions.Backend` by `LingXiaoBaseKAExt`.
"""
allocate_backend(::Nothing, ::Type{T}, dims::Integer...) where {T} = Array{T}(undef, dims...)
@inline allocate_backend(::Nothing, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = Array{T}(undef, Int.(dims))

"""
    pinned_buffer(::Type{T}, dims...) -> AbstractArray
    pinned_buffer(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a host staging buffer. Returns a standard `Array` on CPU; `LingXiaoBaseCUDAExt`
overrides this with page-locked host memory (`CUDA.pin`) for asynchronous transfers.
"""
pinned_buffer(::Type{T}, dims::Integer...) where {T} = pinned_buffer(nothing, T, dims...)
@inline pinned_buffer(::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = pinned_buffer(nothing, T, dims)
pinned_buffer(::Any, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)
@inline pinned_buffer(::Any, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = zeros(T, Int.(dims))

@noinline function _stage_sync(src::AbstractArray)
    sync_fn = _STAGE_SYNC_FN[]
    sync_fn !== nothing && sync_fn(src)
    return nothing
end

"""
    stage_to_host!(dst, src)

Copy `src` (possibly device-resident) into host buffer `dst` and block until completion on
asynchronous backends.
"""
@inline function stage_to_host!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    _is_host_array(src) || _stage_sync(src)
    return dst
end

"""
    sync_array_stream!(A::AbstractArray)

Block until asynchronous device operations producing or consuming `A` have completed.
This is a zero-overhead no-op for host `Array`s and host-backed wrappers. Extended for CUDA
arrays by `LingXiaoBaseCUDAExt`; other device arrays synchronize via `LingXiaoBaseKAExt`.
"""
@inline function sync_array_stream!(A::AbstractArray)
    _is_host_array(A) || _stage_sync(A)
    return nothing
end

"""
    sync_backend(backend)

Block until all queued operations on `backend` have finished.
Extended for `KernelAbstractions.Backend` and `CUDA.CUDABackend` by package extensions.
"""
sync_backend(::Nothing) = nothing

"""
    device_kind(backend) -> String

Return a human-readable identifier for `backend`.
"""
@inline device_kind(::Nothing) = "Nothing"
device_kind(backend) = string(typeof(backend))

"""
    cuda_backend()

Return `CUDA.CUDABackend()` when `CUDA.jl` is loaded (via `LingXiaoBaseCUDAExt`).
"""
function cuda_backend()
    fn = _CUDA_BACKEND_FN[]
    fn === nothing && error(
        "CUDA.jl is not loaded; run `using CUDA` to enable the LingXiaoBaseCUDAExt GPU backend.",
    )
    return fn()
end

@inline function _select_local_gpu_id(local_rank::Integer, ndevices::Integer)::Int
    nd = Int(ndevices)
    nd > 0 || throw(ArgumentError("ndevices must be positive, got $ndevices"))
    return mod(Int(local_rank), nd)
end

function _env_local_rank()::Int
    for key in (
            "OMPI_COMM_WORLD_LOCAL_RANK",
            "MV2_COMM_WORLD_LOCAL_RANK",
            "MPI_LOCALRANKID",
            "SLURM_LOCALID",
            "PMI_LOCAL_RANK",
            "PALS_LOCAL_RANKID",
            "FLUX_TASK_LOCAL_ID",
        )
        val = get(ENV, key, nothing)
        val === nothing && continue
        parsed = tryparse(Int, strip(val))
        parsed !== nothing && parsed >= 0 && return parsed
    end
    return 0
end

"""
    bind_local_gpu!(comm = nothing; device::Union{Nothing, Integer} = nothing) -> Int

Select and bind a local CUDA GPU device for the calling MPI rank, returning the zero-based
device ordinal (or `-1` if `CUDA.jl` is not loaded or no functional GPU devices exist).

Device selection precedence:
1. Explicit `device` keyword argument (validated against `0:(ndevices - 1)`).
2. `local_comm_rank(comm) % ndevices` when `comm !== nothing` (using `MPI.COMM_TYPE_SHARED`).
3. `AMReX.amrex_gpu_device_id()` if AMReX is initialized on a GPU build, otherwise standard
   MPI launcher local-rank environment variables (`OMPI_COMM_WORLD_LOCAL_RANK`,
   `SLURM_LOCALID`, `MPI_LOCALRANKID`, `PMI_LOCAL_RANK`, etc.) modulo `ndevices`.
"""
function bind_local_gpu!(comm = nothing; device::Union{Nothing, Integer} = nothing)::Int
    ndev_fn = _CUDA_NDEVICES_FN[]
    set_fn = _CUDA_SET_DEVICE_FN[]
    (ndev_fn === nothing || set_fn === nothing) && return -1
    ndev = Int(ndev_fn())
    ndev <= 0 && return -1
    dev_id::Int = if device !== nothing
        d = Int(device)
        (0 <= d < ndev) || throw(ArgumentError("GPU device index $d out of range 0:$(ndev - 1)"))
        d
    elseif comm === nothing
        amrex_fn = _AMREX_GPU_DEVICE_FN[]
        adev = amrex_fn === nothing ? -1 : Int(amrex_fn())
        if adev >= 0
            (0 <= adev < ndev) || throw(ArgumentError("AMReX GPU device index $adev out of range 0:$(ndev - 1)"))
            adev
        else
            _select_local_gpu_id(_env_local_rank(), ndev)
        end
    else
        _select_local_gpu_id(local_comm_rank(comm), ndev)
    end
    return Int(set_fn(dev_id))
end
