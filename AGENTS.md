See [README.md](./README.md) for the overview of `LingXiaoBase.jl` (solver-independent foundation package for LingXiaoPlasma).

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and use explicit imports (`using Pkg: sym`) in `src/`.
- Preserve `isbits`, `@inferred` type stability, and `0 B` heap allocations across `Float64` and `Float32` on hot paths (`Bit` masks, SDF shapes in [src/geometry.jl](./src/geometry.jl), unit conversions in [src/units.jl](./src/units.jl), `@_fast_bcast!` / `@_cpu_batch` in [src/execution.jl](./src/execution.jl), `GLLBasis` / `GLLMortar` in [src/basis.jl](./src/basis.jl), and `mark_region_bits!` / `sync_region_bits!` in [ext/LingXiaoBaseAMReXExt.jl](./ext/LingXiaoBaseAMReXExt.jl)).
- Keep `@compile_workload` in [src/LingXiaoBase.jl](./src/LingXiaoBase.jl) in sync with API changes, and document every exported symbol (add internal comments or docstrings only when behavior is not obvious from names and types).
- Commit titles follow `<type>: brief summary` or `<type>(scope): brief summary` (e.g., `feat(basis):`, `perf(distributed):`, `fix:`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `Aqua.test_all` passing with `ambiguities = true`, `piracies = true`, `stale_deps = true`; minimum supported Julia version is `1.11`).
- Keep `LingXiaoBase` solver-independent: never add solver packages to `[deps]`, and keep optional backend/framework integrations (`AMReX`, `CUDA`, `KernelAbstractions`, `MPI`, `Unitful`) in `[weakdeps]` + `ext/`.

# Testing
- Full test suite (`Aqua.jl`, `CommonSolve` verbs, `Bit` masks, SDF shapes, `Unitful` extension, execution macros, backend services, `SimulatedMPIComm`, `AMReX` extension, and `GLLBasis`/`GLLMortar`): `julia --project=. -e 'using Pkg; Pkg.test()'`
- Multi-rank MPI extension test ([test/test_mpi.jl](./test/test_mpi.jl), with `MPI.jl` available in the active environment): `mpiexec -n 2 julia --project=. test/test_mpi.jl`
- Wrap warmup + `@allocated` checks in helper functions (as in [test/runtests.jl](./test/runtests.jl)) to avoid top-level/`@testset` boxing on Julia 1.11.
