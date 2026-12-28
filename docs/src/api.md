# API Reference

All locally defined APIs below are generated automatically from source docstrings via `@autodocs`, followed by the re-exported `CommonSolve` and `MagnetostaticsCore` symbols.

## Package Overview

```@autodocs
Modules = [LingXiaoBase]
Pages = ["LingXiaoBase.jl"]
Private = false
```

## Simulation Interfaces, Callbacks & Timers

```@autodocs
Modules = [LingXiaoBase]
Pages = ["interfaces.jl", "callbacks.jl"]
Private = false
```

## Status Bitmasks

```@autodocs
Modules = [LingXiaoBase.Bit]
Pages = ["bitflags.jl"]
Private = false
```

## Signed-Distance Geometry & Triangle Meshes

```@autodocs
Modules = [LingXiaoBase]
Pages = ["geometry.jl", "triangle_mesh.jl"]
Private = false
```

## Plasma Units & Species

```@autodocs
Modules = [LingXiaoBase]
Pages = ["units.jl"]
Private = false
```

## Execution Macros & Backend Services

```@autodocs
Modules = [LingXiaoBase]
Pages = ["execution.jl", "backends.jl"]
Private = false
```

## AMReX Descriptors, GPU Streams & Cell Loops

```@autodocs
Modules = [LingXiaoBase]
Pages = ["amrex_helpers.jl"]
Private = false
```

## Distributed MPI & Simulated Cluster

```@autodocs
Modules = [LingXiaoBase]
Pages = ["distributed.jl"]
Private = false
```

## GLL Spectral-Element Basis & AMR Mortars

```@autodocs
Modules = [LingXiaoBase]
Pages = ["basis.jl"]
Private = false
```

## Cross-Model Benchmarks & Result I/O

```@autodocs
Modules = [LingXiaoBase]
Pages = ["benchmarks.jl", "benchmark_io.jl"]
Private = false
```

## Re-exported APIs

`LingXiaoBase` re-exports the solver lifecycle verbs from `CommonSolve` and the analytical/empirical magnetic field hierarchy from `MagnetostaticsCore`:

| Upstream Package | Re-exported Symbols | Role |
|---|---|---|
| [`CommonSolve.jl`](https://github.com/SciML/CommonSolve.jl) | `init`, `solve`, `solve!`, `step!` | Standard solver initialization, execution, and time-stepping verbs |
| [`MagnetostaticsCore.jl`](https://github.com/henry2004y/MagnetostaticsCore.jl) | `AbstractMagneticField`, `NullField`, `UniformField`, `Dipole`, `SphericalHarmonicField`, `SphericalHarmonicWorkspace`, `CurrentLoopAnalytic`, `CompositeField`, `ScaledField`, `TransformedField`, `evaluate!` | Shared analytical and spherical-harmonic magnetic field models and zero-allocation evaluation |
