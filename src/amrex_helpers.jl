# ==============================================================================
# Shared AMReX MultiFab descriptors, GPU stream scoping, and cell loops
# (implemented by LingXiaoBaseAMReXExt and LingXiaoBaseAMReXKAExt)
# ==============================================================================

# One counter for all solver packages: a guard private to each package cannot see that
# another package already pushed the Julia stream.
const _AMREX_STREAM_DEPTH = Ref{Int}(0)

"""
    amrex_mf_descriptor(mf) -> AMReX.BatchedMFDescriptor

Return the `AMReX.BatchedMFDescriptor` over the local FABs of the `MultiFab` or `iMultiFab`
`mf`. Descriptors of Julia-owned MultiFabs are cached for the lifetime of `mf`, so repeated
calls do not upload FAB metadata to the device again.

See also [`amrex_mf_descriptor_and_dims`](@ref), [`clear_amrex_descriptor_cache!`](@ref).
"""
function amrex_mf_descriptor end

"""
    amrex_mf_descriptor_and_dims(mf) -> (AMReX.BatchedMFDescriptor, NTuple{3, Int32})

Return the cached [`amrex_mf_descriptor`](@ref) of `mf` with the largest allocated FAB
extent per direction. That extent includes ghost cells, unlike `max_valid_dims` of the
descriptor.
"""
function amrex_mf_descriptor_and_dims end

"""
    clear_amrex_descriptor_cache!()
    clear_amrex_descriptor_cache!(mf)

Drop all cached MultiFab descriptors, or only that of `mf`. Regridding allocates new
MultiFabs and does not need this; call it when the FAB storage behind an existing MultiFab
object was replaced in place.
"""
function clear_amrex_descriptor_cache! end

"""
    with_amrex_stream(f; sync_on_exit::Bool = false)
    with_amrex_stream(f, on_gpu::Bool; sync_on_exit::Bool = false)
    with_amrex_stream(f, grid::AbstractAMReXGrid; sync_on_exit::Bool = false)
    with_amrex_stream(f, mf; sync_on_exit::Bool = false)

Run `f()` with AMReX and Julia GPU kernels queued on the same stream and return its result.
Just calls `f()` when there is no GPU work to order: a CPU build of AMReX, `on_gpu = false`,
a `grid` whose `is_gpu` field is `false`, or a `mf` that is not device-accessible.

Calls nest, also across packages: only the outermost one switches streams. A nested call
with `sync_on_exit = true` still blocks until the queued work has finished. Open scopes from
one task at a time.
"""
function with_amrex_stream end

"""
    parallel_for_cells!(f, on, mfs::Tuple, params = nothing; nghost = (0, 0, 0), workgroup::Int = 128)

Call `f(i, j, k, arrs..., params)` for every index in the valid boxes of the MultiFab `on`,
where `arrs` holds one 4D array view `(i, j, k, n)` per MultiFab in `mfs`.

- `on` only defines the iteration space and may be cell-, face- or node-centered. All `mfs`
  must share its box layout and distribution, but may differ in centering.
- `nghost` (`Int` or `NTuple{3, Int}`) grows each box per direction. `mfs` need enough ghost
  cells for this; it is not checked. Use zero in the collapsed direction of fake-2D grids.
- `params` is passed through unchanged on the CPU. On the GPU, `f` and `params` must be
  `isbits` after `Adapt` conversion.
- `workgroup` limits the number of cells per GPU workgroup.

Cells are visited serially on the CPU and concurrently on the GPU. Boxes grown by `nghost`
overlap, so `f` should write only to `(i, j, k)` of its arrays. Index with `@inbounds` inside
`f`; it is not inherited from the loop.

GPU execution is chosen when `on` is device-accessible and requires `KernelAbstractions` and
`Adapt`. Inside [`with_amrex_stream`](@ref) the kernel is only queued; outside, the call
returns after it has finished.

```julia
parallel_for_cells!(state, (state, rhs), dt) do i, j, k, u, du, dt
    @inbounds u[i, j, k, 1] += dt * du[i, j, k, 1]
end
```
"""
function parallel_for_cells! end

@noinline function _gpu_parallel_for_cells!(
        ::Any, ::Any, ::Tuple, ::Any, ::NTuple{3, Int}, ::Int,
    )::Nothing
    throw(
        ArgumentError(
            "`parallel_for_cells!` on a device-accessible MultiFab requires `KernelAbstractions` " *
                "and `Adapt` (and `using CUDA` for NVIDIA GPUs) to activate `LingXiaoBaseAMReXKAExt`.",
        ),
    )
end

"""
    _launch_batched_3d!(kernel!, on, args...; nghost = (0, 0, 0), workgroup::Int = 128)

Launch a solver-specific `KernelAbstractions` kernel once over all local FABs of `on`, as
`kernel!(backend)(args..., mz; ndrange = (mx, my, mz * n_fabs))`. Here `(mx, my, mz)` is the
largest valid box grown by `nghost`. MultiFabs and descriptors in `args` are replaced by
their `entries` vectors. With `(I, J, K) = @index(Global, NTuple)`, the kernel recovers the
FAB as `(K - 1) ÷ mz + 1` and the box-local offset as `(I - 1, J - 1, (K - 1) % mz)`, and must
skip offsets outside the (grown) `valid_dims` of that FAB.

Stream behaviour follows [`parallel_for_cells!`](@ref).
"""
function _launch_batched_3d! end

@inline _nghost3(ng::Integer)::NTuple{3, Int} = (Int(ng), Int(ng), Int(ng))
@inline _nghost3(ng::NTuple{3, Integer})::NTuple{3, Int} = Int.(ng)

# Favour long x runs, since AMReX FABs are contiguous in x.
@inline function _choose_wg(mx::Int, my::Int, mzf::Int; max_threads::Int = 128)::NTuple{3, Int}
    nx = clamp(mx, 1, clamp(max_threads, 1, 32))
    ny = clamp(my, 1, clamp(max_threads ÷ nx, 1, 8))
    nz = clamp(mzf, 1, max(1, max_threads ÷ (nx * ny)))
    return (nx, ny, nz)
end
