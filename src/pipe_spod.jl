"""
    PipeSPODProblem(weights)

Define a weighted velocity inner product `⟨u,v⟩ = uᴴWv` on `Nr = length(weights)`
radial points, repeated across components. For pipe flow, `weights` are the
non-negative quadrature weights of `∫₀¹ f(r) r dr` (with at least one positive
entry). The input profiles are nodal values.
"""
struct PipeSPODProblem
    # Scalar-profile quadrature weights; repeated across components during analysis.
    weights::Vector{Float64}

    function PipeSPODProblem(weights::AbstractVector{<:Real})
        !isempty(weights) || throw(ArgumentError("weights must be non-empty"))
        all(w -> isfinite(w) && w >= 0, weights) ||
            throw(ArgumentError("weights must be finite and non-negative"))
        any(>(0), weights) || throw(ArgumentError("at least one weight must be positive"))
        return new(Float64.(weights))
    end
end

"""
    analyse(problem::PipeSPODProblem, velocity, dt; nperseg, noverlap=nperseg÷2,
            nmodes=nothing, compute_modes=true, demean=true, window=nothing,
            frequency_callback=nothing)

Compute Welch SPOD using the same estimator and conventions as `SPODProblem`,
weighted by `problem.weights`.

Accepts `(Nr, nc, Nt)` for any `nc >= 1` (e.g. `(Nr, 3, Nt)` for full pipe flow,
`(Nr, 1, Nt)` for a single component, or `(1, 1, Nt)` for a single-point scalar
series). Zero-weight nodes are reconstructed via the right singular vectors
whenever `Σ > 0`.

Returns `(omega, energies, modes, nblocks)` with `energies` of shape
`(min(nc*Nr, nblocks), nperseg)` and `modes` of shape `(Nr, nc, nr, nperseg)`
(or `nothing` when `compute_modes=false`).
"""
function analyse(problem::PipeSPODProblem, velocity::AbstractArray{<:Number,3}, dt::Real;
                 nperseg::Integer, noverlap::Integer=nperseg÷2,
                 nmodes::Union{Nothing,Integer}=nothing, compute_modes::Bool=true,
                 demean::Bool=true, window=nothing, frequency_callback=nothing)
    Nr, nc, _ = size(velocity)
    Nr == length(problem.weights) && nc >= 1 ||
        throw(DimensionMismatch("velocity must have shape (Nr, nc, Nt) with Nr = $(length(problem.weights)) and nc ≥ 1"))
    return _analyse(problem.weights, velocity, dt;
                    nperseg, noverlap, nmodes, compute_modes, demean, window, frequency_callback)
end
