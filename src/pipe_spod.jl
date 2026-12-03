"""
    PipeSPODProblem(weights)

Define a weighted velocity inner product `⟨u,v⟩ = uᴴWu` on `Nr = length(weights)`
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

Accepts `(Nr, nc, Nt)` for any `nc >= 1`, `(Nr, Nt)` for a single component,
or `(Nt,)` when `Nr == 1`. Zero-weight nodes are reconstructed via the right
singular vectors whenever `Σ > 0`.

Returns `(omega, energies, modes, nblocks)` with `energies` of shape
`(min(nc*Nr, nblocks), nperseg)` and `modes` of shape `(Nr, nc, nr, nperseg)`,
`(Nr, nr, nperseg)` or `(nr, nperseg)` (or `nothing` when `compute_modes=false`).
"""
function analyse(problem::PipeSPODProblem, velocity::AbstractArray{<:Number,3}, dt::Real;
                 nperseg::Integer, noverlap::Integer=nperseg÷2,
                 nmodes::Union{Nothing,Integer}=nothing, compute_modes::Bool=true,
                 demean::Bool=true, window=nothing, frequency_callback=nothing)

    # Validate shape, sample spacing and Welch settings before allocating work.
    Nr, nc, Nt = size(velocity)
    Nr == length(problem.weights) && nc >= 1 ||
        throw(DimensionMismatch("velocity must have shape (Nr, nc, Nt) with Nr = $(length(problem.weights)) and nc ≥ 1"))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    2 <= nperseg <= Nt || throw(ArgumentError("require 2 ≤ nperseg ≤ Nt"))
    0 <= noverlap < nperseg || throw(ArgumentError("invalid overlap"))
    all(isfinite, velocity) || throw(ArgumentError("velocity must be finite"))

    win = isnothing(window) ? 0.5 .- 0.5cos.(2π .* (0:nperseg-1) ./ nperseg) : Float64.(window)
    length(win) == nperseg && all(isfinite, win) && sum(abs2, win) > 0 ||
        throw(ArgumentError("window must be finite, nonzero and have length nperseg"))
    starts = 1:(nperseg-noverlap):(Nt-nperseg+1)
    nblocks = length(starts)
    ndof = nc * Nr
    rankmax = min(ndof, nblocks)
    nr = !compute_modes || isnothing(nmodes) ? min(3, rankmax) : nmodes
    1 <= nr <= rankmax || throw(ArgumentError("nmodes must lie in 1:min(nc*Nr, nblocks)"))

    # View the input as spatial rows and temporal columns, without copying it.
    data = reshape(velocity, ndof, Nt)
    meanprofile = zeros(ComplexF64, ndof)
    if demean
        for t in axes(data, 2)
            @views meanprofile .+= data[:, t]
        end
        meanprofile ./= Nt
    end

    # Reuse one contiguous block and one in-place FFT plan for all realisations.
    block = Matrix{ComplexF64}(undef, ndof, nperseg)
    plan = plan_bfft!(block, 2; flags=FFTW.ESTIMATE)
    spectra = Array{ComplexF64}(undef, ndof, nperseg, nblocks)

    for (b, start) in enumerate(starts)
        @views block .= (data[:, start:start+nperseg-1] .- meanprofile) .* transpose(win)
        plan * block
        @views spectra[:, :, b] .= block
    end

    # Convert FFT bin order to signed angular frequencies.
    bins = [j <= (nperseg-1)÷2 ? j : j-nperseg for j in 0:nperseg-1]
    order = sortperm(bins)
    omega = (2π/(nperseg*dt)) .* bins[order]
    rootweights = sqrt.(repeat(problem.weights, nc))
    pos_idx = findall(>(0), rootweights)
    zero_idx = findall(iszero, rootweights)
    scale = sqrt(dt/(2π*sum(abs2, win)*nblocks))

    energies = Matrix{Float64}(undef, rankmax, nperseg)
    modes = compute_modes ? Array{ComplexF64}(undef, Nr, nc, nr, nperseg) : nothing
    weighted = Matrix{ComplexF64}(undef, ndof, nblocks)
    modecolumns = compute_modes ? reshape(modes, ndof, nr, nperseg) : nothing

    # Refill one contiguous matrix before each destructive LAPACK factorisation.
    for (j, k) in enumerate(order)
        @views @. weighted = rootweights * spectra[:, k, :] * scale

        # Consumers may project these realisations before LAPACK overwrites them.
        isnothing(frequency_callback) || frequency_callback(omega[j], weighted)

        if compute_modes
            F = svd!(weighted)
            @views energies[:, j] .= abs2.(F.S)
            if isempty(zero_idx)
                @views modecolumns[:, :, j] .= F.U[:, 1:nr] ./ rootweights
            else
                @views modecolumns[pos_idx, :, j] .= F.U[pos_idx, 1:nr] ./ rootweights[pos_idx]
                s_tol = eps(Float64) * F.S[1]
                for m in 1:nr
                    if F.S[m] > s_tol
                        @views mul!(modecolumns[zero_idx, m, j], spectra[zero_idx, k, :], F.V[:, m],
                                    scale / F.S[m], 0.0)
                    else
                        @views modecolumns[zero_idx, m, j] .= 0
                    end
                end
            end
        else
            # Energy-only analysis never constructs singular vectors or modes.
            @views energies[:, j] .= abs2.(svdvals!(weighted))
        end
    end

    return (; omega, energies, modes, nblocks)
end

function analyse(problem::PipeSPODProblem, velocity::AbstractMatrix{<:Number}, dt::Real; kwargs...)
    Nr, Nt = size(velocity)
    res = analyse(problem, reshape(velocity, Nr, 1, Nt), dt; kwargs...)
    modes = isnothing(res.modes) ? nothing : dropdims(res.modes; dims=2)
    return (; res.omega, res.energies, modes, res.nblocks)
end

function analyse(problem::PipeSPODProblem, velocity::AbstractVector{<:Number}, dt::Real; kwargs...)
    Nt = length(velocity)
    res = analyse(problem, reshape(velocity, 1, 1, Nt), dt; kwargs...)
    modes = isnothing(res.modes) ? nothing : dropdims(res.modes; dims=(1, 2))
    return (; res.omega, res.energies, modes, res.nblocks)
end
