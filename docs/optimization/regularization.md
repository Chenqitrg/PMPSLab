# ALS regularization contract

`AbstractRegularization <: AlgorithmsInterface.Algorithm` describes a policy for
the local ALS equation and its auxiliary updates. `ALSSplit.regularization` holds
the policy. `SplitState.regularization` holds only numerical buffers, which may be
`nothing`. Neither the state nor its snapshot stores the algorithm or policy.

Implement these four qualified PMPSLab methods for a new policy:

| Method | Contract |
| --- | --- |
| `initialize_regularization(policy, mps, squared_norm)` | Allocate buffers without changing the MPS. `squared_norm` is the original target norm squared. A stateless policy returns `nothing`. |
| `regularized_solution(policy, buffers, solver, state, site, initial, environment, rhs)` | Return the local solution with the spaces and scalar precision of `initial`. Read the current state and buffers without modifying them. |
| `update_regularization!(policy, buffers, state, site)` | Update only auxiliary buffers, after the new site tensor and affected transfer caches have been committed. Return `nothing`. |
| `restore_regularization(policy, saved, mps, squared_norm)` | Check numerical compatibility and return independent buffers preserving saved history. A stateless policy explicitly accepts `nothing`. |

The local equation uses a tensor layout with the physical index as output and
both virtual indices as inputs. `environment` is the normal transfer environment;
`rhs` is the mixed-environment contraction in that layout. The provided `solver`
comes from TensorLinearSolveLab. A regularizer may transform the equation before
calling it. It must not replace the MPS container, caches or traversal cursor.

Two optional, read-only reporting methods have defaults:

| Method | Default and meaning |
| --- | --- |
| `regularization_scale(policy, state)` | `1.0`; a positive finite divisor for local and exact reconstruction errors. |
| `regularization_penalty(policy, state)` | `nothing`; an optional real scalar reported in `SplitProgress.penalty`. |

Reported `local_cost` and `exact_error` remain reconstruction errors divided by
the reporting scale; they are not the total regularized objective. Stopping rules
use the selected reconstruction error. A policy without a scalar penalty need not
invent one. The generic driver makes no assumptions about ADMM or penalty decay.

Both policy and buffer type participate in solution/update dispatch. Two policies
may therefore use `nothing` buffers and still implement different equations.
There is no required abstract buffer parent, configuration equality, hash, registry
or algorithm identifier. Missing required methods fail through ordinary dispatch.

## Built-in policies

`NoRegularization` uses `nothing`, solves the original equation, and performs no
auxiliary update. It uses both reporting defaults.

`NuclearNorm` owns the ADMM auxiliary and dual tensors, the target normalization,
and penalty conversion to the MPS scalar precision. Its reporting scale is the
target norm squared. Its sweep-dependent penalty is rounded and validated in one
method shared by the local equation, auxiliary update and progress report.
`GeometricDecay` is its current concrete schedule; it is not a required component
of other regularization policies.

## Restart and algorithm changes

Snapshots copy the numerical buffers; restoration calls the explicitly supplied
policy. Validate shapes and mathematical state requirements in
`restore_regularization`, without comparing configurations. Changed parameters
can reuse compatible buffers. A change requiring different buffers, traversal or
stopping history needs a newly initialized state. The caller is responsible for
choosing a mathematically compatible continuation, including error units.

The stateless ridge fixture in
`test/optimization/split/regularization_contract_test.jl` exercises a different
local equation, reporting scale, JLD2 restart and explicitly changed parameters.
