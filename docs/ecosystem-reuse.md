# Ecosystem reuse decisions

Updated: 2026-11-06. Scope: AlgorithmConfigLab, AlgorithmLogLab,
AlgorithmDataLab and ExecutionLab. Package versions must not change without
an explicit request.

## Adopted: Accessors and ConstructionBase

Use Accessors directly for configuration updates (`@set`, `@reset`, Julia dot
and index paths). Remove AlgorithmConfigLab's update macros and path engine.
Accept the libraries' ordinary semantics rather than preserve the old DSL.
Use standard constructors; put invariants in inner constructors. Do not add a
blanket configuration reconstruction adapter. ConstructionBase owner hooks
remain available for genuinely special types. Tree construction and JSON
interchange remain AlgorithmConfigLab responsibilities.

The old update code ignored construction metadata, dropping non-inferable type
tags and rejecting derived-field configurations. Removing that code shifts
reconstruction to the standard protocol. Tree/JSON keyword metadata no longer
claims to control updates; Julia properties and positional construction do.

## Adopted: standard logging composition

AlgorithmLogLab was reduced to event schemas, field codecs and registry inspection,
then migrated into ExperimentLab. The standalone local package is now retired.
Applications use `event_record(registry, event)` to obtain plain `event`/`data`
keywords, then use Julia Logging, LoggingExtras and LoggingFormats directly.
The old custom logger, sink, file wrapper and Julia-internal exception routing
were removed. ExperimentLab now adds record-bound log scopes using LoggingExtras
and LoggingFormats, with append, flush, ownership fields, and propagated write
errors. These libraries are runtime dependencies of ExperimentLab.

Direct library composition retains standard filtering and exception behavior.
ExperimentLab's bound scopes explicitly propagate logging output failures.
Neither interface promises the old damaged-tail checks, failed-sink state,
generated log-record UUIDs, or custom logger descriptions.

## Evaluated: direct MLflow tracking

The user accepts upstream semantics and does not require the existing Ref tree,
event schema, or configuration interfaces to survive. A direct prototype is in
[evaluations/mlflow](evaluations/mlflow/README.md), using MLFlowClient 0.10.0,
MLflow 3.14.0, JLD2, and standard Julia logging composition. It has no Lab-package
dependencies or compatibility adapter. Thirty checks passed, including fresh
process reads after server restart, a TensorKit round trip, per-step metrics,
child measurements, memory-only asynchronous measurement, retained failure logs,
and HTTP artifact upload/download.

Feasibility was confirmed, but adoption is now deferred: the user prefers a
native Julia workflow without a Python tracking server. The prototype uses a
local/shared artifact directory for direct
large-tensor writes; the current Julia client's ordinary proxy API buffers full
files. Explicit Unix-millisecond timestamps avoid a confirmed client-default bug.
MLflow does not supply graphical configuration construction, typed Julia object
serialization, task scheduling, or our previous pin/provenance invariants.
JLD2 and ordinary Julia/application code supply the needed remaining behavior.
No production-package migration or deletion has occurred in this evaluation.

## Current candidate: DrWatson and a local file convention

The user requested DrWatson evaluation because MLflow's server/client setup adds
unwanted complexity. The standalone prototype is in
[evaluations/drwatson](evaluations/drwatson/README.md). It uses DrWatson 2.19.1,
JLD2, existing Julia logging packages, and DataFrames for result collection.
No server, Python runtime, Lab dependency, or compatibility adapter is involved.
The minimal example ran successfully, and 18 checks passed in a fresh Julia
process, including configuration/tensor/result restoration, log fields, shared
snapshot references, summary collection, and cache reuse semantics.

DrWatson supplies naming, saving/loading, Git tagging, optional caching, parameter
combinations, and summary collection. It does not supply run objects or enforce
run/state/measurement relationships. The prototype expresses those with a fresh
directory per run, relative snapshot paths, and small records. Large tensors stay
outside the directory scanned by `collect_results`.

`produce_or_load` is optional caching by filename, not an independent execution
record. It can reuse a file even when the calculation implementation changes.
Do not make it the default for repeated experiments. No package migration or
deletion has been performed during this evaluation.

## PMPS configuration: Base.@kwdef

PMPSLab defines its configuration structs with `Base.@kwdef`. Keyword constructors
provide defaults and infer type parameters; checked inner constructors validate
stopping criteria, decay schedules and split options. Accessors still owns updates.
PMPS uses Julia's default equality and hashing. There is no configuration-key
protocol or equality check binding an algorithm to a workspace or snapshot.
Applications choose their own experiment identifiers and cache keys.

This replaces PMPSLab's earlier use of `Configurations.@option`. PMPS no longer
depends directly on Configurations or defines dictionary-conversion hooks. Its
experiment examples use caller-owned JSON parameter schemas and ordinary keyword
constructors; JLD2 preserves complete Julia algorithms and numerical checkpoints.
See `examples/optimization/12_configuration_json.jl` for the JSON boundary.

LatticeIteratorLab and TensorLinearSolveLab also use `Base.@kwdef` and inherit
`AI.Algorithm` through their domain families. They no longer depend on Configurations
or ExperimentLab, or provide configuration registries and custom policy display.
A.I. owns algorithm display, including tree display when available upstream.

## PMPS execution: domain families and AlgorithmsInterface protocols

Domain families for split algorithms, initialization, gauge fixing, transfer
policies and regularization inherit `AI.Algorithm`. Their documented operations
provide meaningful extension boundaries. `SplitState` directly inherits `AI.State`,
and stopping criteria directly inherit `AI.StoppingCriterion`.
`AI.initialize_state`, `AI.increment!` and `AI.solve_loop!` retain the native lifecycle.
States and snapshots contain numerical data rather than algorithm configurations;
execution and restoration receive the algorithm explicitly. No generic configuration
equality or hashing is added. See [regularization](optimization/regularization.md)
for required numerical methods and optional reporting methods.

## PMPS transfer adapters and truncation

PMPS transfer policies implement `transfer_at(bra, ket, site, policy)`.
The common adapters pass generated factors to `PeriodicProductsLab` for cache
construction and repair; valid cache segments stay untouched. `expectation`
uses a separate sequential product so each site factor is generated only once.

`combine_truncation` remains local pending upstream canonicalization in
MatrixAlgebraKit. Version 0.6.9 flattens intersections and removes `NoTruncation`,
but does not deduplicate repeated policies or reduce compatible rank/error
policies. Replace this helper only after those rules are available upstream and
repeated transfer multiplication is checked for numerical and compilation cost.
No upstream dependency or package version is changed by this simplification.

## Deferred candidates

These are recorded for later evaluation, not approved implementation work.
We may change our own APIs and goals to fit maintained libraries; exact behavior
compatibility and production migration are not requirements.

| Candidate | Possible responsibility | Boundary to evaluate |
| --- | --- | --- |
| [AbstractTrees](https://github.com/JuliaCollections/AbstractTrees.jl) | Configuration and data-reference tree traversal/display | It does not parse graphical constructor input; keep domain references separate from display views |
| [JLD2](https://github.com/JuliaIO/JLD2.jl) | Tensor/object storage backend | Small dense TensorKit round trips passed in the evaluation; broader tensor types and retention policies remain separate questions |

ExecutionLab already builds on Julia tasks and synchronization. Reassess whether
its cooperative step/pause protocol is needed before adopting a larger scheduler.

## Evaluation principle

Prefer deleting our generic machinery over wrapping third-party APIs to preserve
it. Start with a small real-use example, measure the resulting code and public
surface, and retain only behavior that serves an actual algorithm use case.
