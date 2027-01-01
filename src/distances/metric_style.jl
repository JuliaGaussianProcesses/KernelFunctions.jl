"""
    MetricStyle

Trait that describes how a metric can be evaluated, see [`KernelFunctions.metric_style`](@ref).
"""
abstract type MetricStyle end

"""
    PairwiseStyle()

The metric can only be evaluated for one pair of observations at a time.
"""
struct PairwiseStyle <: MetricStyle end

"""
    ReductionStyle(op)

The metric `d` is a reduction over the features of the observations `a` and `b`, i.e., it
is equal to

```julia
Distances.eval_end(d, reduce(op, Distances.eval_op.(d, a, b)))
```

Hence it can be evaluated for all pairs of observations at once, which is required on the GPU.
The operator `op` has to be `+` or `&`.
"""
struct ReductionStyle{F} <: MetricStyle
    op::F
end

"""
    metric_style(d::PreMetric)

Return the [`KernelFunctions.MetricStyle`](@ref) of the metric `d`.

It is `PairwiseStyle()` by default. Kernels with a custom metric `MyMetric` can be evaluated
on the GPU if `Distances.eval_op`, `Distances.eval_end` and `Distances.result_type` are
implemented for it, its instances are `isbits`, and it is declared to be a reduction:

```julia
KernelFunctions.metric_style(::MyMetric) = KernelFunctions.ReductionStyle(+)
```
"""
metric_style(::PreMetric) = PairwiseStyle()
metric_style(::Cityblock) = ReductionStyle(+)
metric_style(::Euclidean) = ReductionStyle(+)
metric_style(::SqEuclidean) = ReductionStyle(+)
