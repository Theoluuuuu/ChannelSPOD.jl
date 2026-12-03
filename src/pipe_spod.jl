# Definition of the pipe-flow SPOD, in the structure of the channel `SPODProblem`
# and `analyse`: the same Welch estimator, written out for the radial grid and
# the inner product of the pipe.
#
# Velocities stack (u_r, u_θ, u_z) on the radial grid of the data, such as that of
# the DNS, with the weights of ∫ f r dr on it. The inner product is
#
#     ⟨u, v⟩ = ∫₀¹ (u_r* v_r + u_θ* v_θ + u_z* v_z) r dr ≈ uᴴ W v,
#
# without the factor 2 of an area average, so that SPOD modes are orthonormal
# in the norm of the pipe resolvent response modes (9-month report, Section
# 3.3.3) and can be projected onto them through `frequency_callback`.
#
# Sign convention: that of the report, a mode exp(i(k_θθ + αk_z z - ω_k t)), so
# a signal exp(-iω_k t) peaks at the positive returned `omega` = ω_k. Resolvent.jl's
# `PipeResolvent` takes exp(+iΩt), so its Ω is -omega.

"""
    PipeSPODProblem(weights)

Define a weighted inner product `⟨u,v⟩ = uᴴ W v` over `Nr = length(weights)`
spatial points, repeated across all velocity components supplied to `analyse`.
For full-pipe radial profiles `(u_r, u_θ, u_z)`, `weights` are the weights of
`∫₀¹ f r dr` on the radial grid (such as openpipeflow's `intrdr`); a single
point (e.g. `PipeSPODProblem([1.0])` on the centreline) and zero-weight boundary
or axis nodes (`w >= 0`, with at least one positive weight) are also accepted.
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

raw"""
    analyse(problem::PipeSPODProblem, velocity, dt; nperseg, noverlap=nperseg÷2,
            nmodes=nothing, compute_modes=true, demean=true, window=nothing,
            frequency_callback=nothing)

Compute Welch SPOD from uniformly sampled data in one of three layouts:
- `(Nr, nc, Nt)` with `Nr == length(problem.weights)` and any `nc ≥ 1`
  (e.g. `nc = 3` for ``(u_r, u_θ, u_z)``, `nc = 1` for a single component);
- `(Nr, Nt)` for a single component (`nc = 1`), returning `modes` of shape `(Nr, nr, nperseg)`;
- `(Nt,)` for a single-point scalar series (`Nr = 1`), returning `modes` of shape `(nr, nperseg)`.

Real or complex input is accepted and preserved.

# Mathematical definition

Let ``q_n ∈ ℂ^{n_c N_r}`` stack the ``n_c`` component profiles at time ``nΔt``.
For `demean=true`, subtract the full-record mean ``μ = N_t^{-1}∑_n q_n``, which
at ``(k_θ, k_z) = (0, 0)`` removes the mean profile; otherwise use ``μ=0``.

Split the record into ``B`` overlapping blocks of length ``L = nperseg`` and
stride ``L-noverlap``, discarding an incomplete final block. For block start
``s_b`` and real window ``w_n``, define the unnormalised Fourier realisation

```math
\hat q_b(ω_k) = \sum_{n=0}^{L-1} w_n (q_{s_b+n}-μ) e^{+2πikn/L},
\qquad ω_k = \frac{2πk}{LΔt},
```

so a mode ``e^{i(k_θθ + αk_z z - ω t)}`` appears at positive ``ω``. Frequencies
are returned in increasing signed order, with the even-length Nyquist bin on
the negative side. The default window is periodic Hann.

Let ``W`` be the diagonal matrix of `problem.weights` repeated ``n_c`` times,
and ``Q_k`` collect the ``B`` Fourier realisations as columns. The cross-spectral
density estimate and its weighted factor are

```math
c = \frac{Δt}{2πB\sum_n w_n^2},\qquad
S_k = c Q_k Q_k^H,\qquad X_k=\sqrt{c}\,W^{1/2}Q_k.
```

The thin SVD ``X_k=U_kΣ_kV_k^H`` gives energies ``λ_j=Σ_{jj}^2`` and modes
``ψ_j=W^{-1/2}U_{k,j}`` on positive-weight nodes (and ``ψ_j=(\sqrt{c}/Σ_{jj})Q_k V_{k,j}``
on any zero-weight node when ``Σ_{jj}>0``), so ``S_kWψ_j=λ_jψ_j`` and
``ψ_i^HWψ_j=δ_{ij}``. Energies are two-sided densities per unit angular frequency,
and with ``Δω=2π/(LΔt)``

```math
\sum_{k,j}λ_j(ω_k)Δω =
\frac{\sum_{b,n} w_n^2 (q_{s_b+n}-μ)^H W (q_{s_b+n}-μ)}
     {B\sum_n w_n^2}.
```

An optional `frequency_callback(omega, X)` is called for each frequency before
factorisation, with the weighted matrix ``X_k``. Treat it as read-only and do
not retain it. For response modes `Psi` with `Psi' * W * Psi = I`, the rows of
`(sqrt.(diag(W)) .* Psi)' * X` are their projected realisations.

# Return values

Return `(omega, energies, modes, nblocks)`:
- `omega`: `nperseg` signed angular frequencies ``ω_k``.
- `energies`: `(min(nc*Nr, nblocks), nperseg)`, every eigenvalue supported by
  the sample rank, independently of `nmodes`.
- `modes`: `(Nr, nc, nr, nperseg)` for 3D input, `(Nr, nr, nperseg)` for 2D
  input, or `(nr, nperseg)` for 1D input, where `nr=nmodes` or at most three by
  default. `compute_modes=false` returns `nothing` and ignores `nmodes`.
- `nblocks`: number of complete Welch blocks.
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

    # View the input as stacked component rows and temporal columns, without copying it.
    # Demeaning is fused with windowing below; only the mean profile is stored.
    data = reshape(velocity, ndof, Nt)
    meanprofile = zeros(ComplexF64, ndof)
    if demean
        for t in axes(data, 2)
            @views meanprofile .+= data[:, t]
        end
        meanprofile ./= Nt
    end

    # Reuse one contiguous block and one in-place FFT plan for all realisations.
    # The full transform ensemble is retained, O(nc*Nr * L * B).
    block = Matrix{ComplexF64}(undef, ndof, nperseg)
    plan = plan_bfft!(block, 2; flags=FFTW.ESTIMATE)
    spectra = Array{ComplexF64}(undef, ndof, nperseg, nblocks)

    for (b, start) in enumerate(starts)
        @views block .= (data[:, start:start+nperseg-1] .- meanprofile) .* transpose(win)
        plan * block
        @views spectra[:, :, b] .= block
    end

    # Convert FFT bin order to signed angular frequencies ω_k. The normalisation
    # includes the window energy, number of blocks and conversion from Hz to rad/s.
    bins = [j <= (nperseg-1)÷2 ? j : j-nperseg for j in 0:nperseg-1]
    order = sortperm(bins)
    omega = (2π/(nperseg*dt)) .* bins[order]
    # Square roots of the quadrature weights, repeated across all nc components.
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
