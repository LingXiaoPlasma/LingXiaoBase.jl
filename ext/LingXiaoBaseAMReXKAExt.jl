module LingXiaoBaseAMReXKAExt

using AMReX: AMReX
using KernelAbstractions: KernelAbstractions, @index, @kernel, CPU
using LingXiaoBase: LingXiaoBase, _choose_wg, _nghost3, amrex_mf_descriptor, with_amrex_stream
import LingXiaoBase: _gpu_parallel_for_cells!, _launch_batched_3d!

const _AnyMultiFab = Union{AMReX.JlMultiFab, AMReX.JliMultiFab}

@inline _unwrap_entries(x) = x
@inline _unwrap_entries(d::AMReX.BatchedMFDescriptor) = d.entries
@inline _unwrap_entries(mf::_AnyMultiFab) = amrex_mf_descriptor(mf).entries

function _launch_batched_3d!(
        kernel!::K, on::_AnyMultiFab, args...;
        nghost::Union{Integer, NTuple{3, Integer}} = (0, 0, 0), workgroup::Int = 128,
    )::Nothing where {K}
    desc = amrex_mf_descriptor(on)
    nf = desc.n_fabs
    mx, my, mz = Int.(desc.max_valid_dims) .+ 2 .* _nghost3(nghost)
    (nf > 0 && mx > 0 && my > 0 && mz > 0) || return nothing
    kern = kernel!(KernelAbstractions.get_backend(desc.entries))
    kargs = map(_unwrap_entries, args)
    # Without an enclosing scope, later AMReX calls run on a different stream and would
    # not wait for this kernel.
    standalone = LingXiaoBase._AMREX_STREAM_DEPTH[] == 0
    with_amrex_stream(on; sync_on_exit = standalone) do
        kern(
            kargs..., mz;
            ndrange = (mx, my, mz * nf),
            workgroupsize = _choose_wg(mx, my, mz * nf; max_threads = workgroup),
        )
    end
    return nothing
end

@kernel function _cells_kernel!(f, on_entries, entries, params, nghost::NTuple{3, Int}, mz::Int)
    I, J, K = @index(Global, NTuple)
    fab = (K - 1) ÷ mz + 1
    i0, j0, k0 = I - 1, J - 1, (K - 1) % mz
    e = @inbounds on_entries[fab]
    nx, ny, nz = Int.(e.valid_dims) .+ 2 .* nghost
    if i0 < nx && j0 < ny && k0 < nz
        ilo, jlo, klo = Int.(e.valid_lo) .- nghost
        arrs = map(d -> @inbounds(d[fab].arr), entries)
        @inline f(ilo + i0, jlo + j0, klo + k0, arrs..., params)
    end
end

function _check_layout(on::_AnyMultiFab, mfs::Tuple)::Nothing
    nf = amrex_mf_descriptor(on).n_fabs
    dev = AMReX.is_device_accessible(on)
    for mf in mfs
        amrex_mf_descriptor(mf).n_fabs == nf ||
            throw(DimensionMismatch("parallel_for_cells!: `mfs` must have the same local FABs as `on`"))
        AMReX.is_device_accessible(mf) == dev ||
            throw(ArgumentError("parallel_for_cells!: `mfs` and `on` must reside in the same memory space"))
    end
    return nothing
end

# The compiler error for a captured heap object does not name the offending argument.
function _check_gpu_isbits(kern, name::String, x)::Nothing
    isbits(KernelAbstractions.argconvert(kern, x)) || throw(
        ArgumentError(
            "parallel_for_cells!: `$name` must be isbits on the GPU, got $(typeof(x)); " *
                "pass captured data through isbits `params`",
        ),
    )
    return nothing
end

function _gpu_parallel_for_cells!(
        f::F, on::_AnyMultiFab, mfs::Tuple, params::P, nghost::NTuple{3, Int}, workgroup::Int,
    )::Nothing where {F, P}
    _check_layout(on, mfs)
    backend = KernelAbstractions.get_backend(amrex_mf_descriptor(on).entries)
    if !(backend isa CPU)
        kern = _cells_kernel!(backend)
        _check_gpu_isbits(kern, "f", f)
        _check_gpu_isbits(kern, "params", params)
    end
    _launch_batched_3d!(
        _cells_kernel!, on, f, on, map(_unwrap_entries, mfs), params, nghost;
        nghost = nghost, workgroup = workgroup,
    )
    return nothing
end

end # module LingXiaoBaseAMReXKAExt
