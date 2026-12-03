"""
    SPODProblem(Ny::Integer)
    SPODProblem(weights::AbstractVector{<:Real})

Define the weighted velocity inner product `⟨u,v⟩ = uᴴWv`, repeated across
velocity components, for nodal profiles on a 1D wall-normal or radial grid.

- `SPODProblem(Ny)` uses Clenshaw–Curtis weights `chebws(Ny) ./ 2` on `Ny`
  Chebyshev–Lobatto points from +1 to -1, approximating
  `(1/2)∫₋₁¹ u(y)ᴴv(y) dy`.
- `SPODProblem(weights)` accepts user-supplied non-negative quadrature weights
  (with at least one positive entry), e.g. `∫₀¹ f(r) r dr` weights for pipe
  flow or `[1.0]` for a single-point scalar series.

`PipeSPODProblem` is an alias for `SPODProblem`.
"""
struct SPODProblem
    # Scalar-profile quadrature weights; repeated across components during analysis.
    weights::Vector{Float64}

    function SPODProblem(weights::AbstractVector{<:Real})
        !isempty(weights) || throw(ArgumentError("weights must be non-empty"))
        all(w -> isfinite(w) && w >= 0, weights) ||
            throw(ArgumentError("weights must be finite and non-negative"))
        any(>(0), weights) || throw(ArgumentError("at least one weight must be positive"))
        return new(Float64.(weights))
    end

    function SPODProblem(Ny::Integer)
        Ny >= 2 || throw(ArgumentError("at least two wall-normal points are required"))
        return new(chebws(Int(Ny)) ./ 2)
    end
end

const PipeSPODProblem = SPODProblem

raw"""
    analyse(problem::SPODProblem, velocity, dt; nperseg, noverlap=nperseg÷2,
            nmodes=nothing, compute_modes=true, demean=true, window=nothing,
            frequency_callback=nothing)

Compute Welch SPOD of one spatial Fourier pair from uniformly sampled nodal
velocities of shape `(N, nc, Nt)` with `N = length(problem.weights)` and
`nc >= 1` (e.g. `(N, 3, Nt)` for three components, `(N, 1, Nt)` for a single
component, or `(1, 1, Nt)` for a single-point scalar series). Real or complex
input is accepted and preserved.

# Mathematical definition

Let ``q_n ∈ ℂ^{N_c N}`` stack the ``N_c`` velocity profiles at time ``nΔt``.
For `demean=true`, subtract the full-record mean ``μ = N_t^{-1}∑_n q_n``;
otherwise use ``μ=0``. This is not separate mean subtraction within each block.

Split the record into ``B`` overlapping blocks of length ``L = nperseg`` and
stride ``L-noverlap``, discarding an incomplete final block. For block start
``s_b`` and real window ``w_n``, define the unnormalised Fourier realisation

```math
\hat q_b(ω_k) = \sum_{n=0}^{L-1} w_n (q_{s_b+n}-μ) e^{+2πikn/L},
\qquad ω_k = \frac{2πk}{LΔt}.
```

Thus a signal ``e^{-iωt}`` appears at positive ``ω``. Frequencies are returned
in increasing signed order, with the even-length Nyquist bin on the negative
side. The default window is periodic Hann, ``w_n=(1-\cos(2πn/L))/2``.

Let ``W`` be the diagonal quadrature matrix, repeated across the ``N_c``
components, and ``Q_k`` collect the ``B`` Fourier realisations as columns.
The cross-spectral density estimate and its weighted factor are

```math
c = \frac{Δt}{2πB\sum_n w_n^2},\qquad
S_k = c Q_k Q_k^H,\qquad X_k=\sqrt{c}\,W^{1/2}Q_k.
```

The thin SVD ``X_k=U_kΣ_kV_k^H`` gives energies ``λ_j=Σ_{jj}^2`` and velocity
modes ``ψ_j=W^{-1/2}U_{k,j}`` (zero-weight nodes are reconstructed via the right
singular vectors ``(\sqrt{c}/Σ_{jj}) Q_k V_{k,j}`` whenever ``Σ_{jj} > 0``).
Hence ``S_kWψ_j=λ_jψ_j`` and ``ψ_i^HWψ_j=δ_{ij}``. Energies are two-sided
densities **per unit angular frequency**, without an additional kinetic-energy
factor ``1/2`` or Fourier conjugacy multiplicity. With ``Δω=2π/(LΔt)``,
Parseval's identity gives

```math
\sum_{k,j}λ_j(ω_k)Δω =
\frac{\sum_{b,n} w_n^2\lVert q_{s_b+n}-μ\rVert_W^2}
     {B\sum_n w_n^2}.
```

This is a window-weighted block average, not necessarily the unweighted
full-record variance. At each frequency the fraction captured by ``r`` modes
is ``\sum_{j=1}^r λ_j / \sum_{j=1}^{R} λ_j``, where ``R=min(N_c N,B)``.
It is undefined at zero total energy. Implicit eigenvalues beyond ``R`` are zero.

An optional `frequency_callback(omega, X)` is called for each frequency before
factorisation, with the weighted matrix ``X_k`` defined above. Treat this matrix
as read-only and do not retain it: its storage is reused. This permits direct
projection onto another weighted-orthonormal basis without forming SPOD modes.

# Return values

Return `(omega, energies, modes, nblocks)`:
- `omega`: `nperseg` signed angular frequencies.
- `energies`: `(min(nc*N, nblocks), nperseg)`, always including every eigenvalue
  supported by the sample rank, independently of `nmodes`.
- `modes`: `(N, nc, nr, nperseg)`, where `nr=nmodes` or at most three by default.
  `compute_modes=false` returns `nothing` and ignores `nmodes`.
- `nblocks`: number of complete Welch blocks (overlap does not make them independent).

An explicit mode count must lie in `1:min(nc*N, nblocks)`. Modes at zero energy
are arbitrary, and repeated eigenvalues determine a subspace, not unique modes.
"""
function analyse(problem::SPODProblem, velocity::AbstractArray{<:Number,3}, dt::Real;
                 nperseg::Integer, noverlap::Integer=nperseg÷2,
                 nmodes::Union{Nothing,Integer}=nothing, compute_modes::Bool=true,
                 demean::Bool=true, window=nothing, frequency_callback=nothing)

    # Validate shape, sample spacing and Welch settings before allocating work.
    N, nc, Nt = size(velocity)
    N == length(problem.weights) && nc >= 1 ||
        throw(DimensionMismatch("velocity must have shape (N, nc, Nt) with N = $(length(problem.weights)) and nc ≥ 1"))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    2 <= nperseg <= Nt || throw(ArgumentError("require 2 ≤ nperseg ≤ Nt"))
    0 <= noverlap < nperseg || throw(ArgumentError("invalid overlap"))
    all(isfinite, velocity) || throw(ArgumentError("velocity must be finite"))

    win = isnothing(window) ? 0.5 .- 0.5cos.(2π .* (0:nperseg-1) ./ nperseg) : Float64.(window)
    length(win) == nperseg && all(isfinite, win) && sum(abs2, win) > 0 ||
        throw(ArgumentError("window must be finite, nonzero and have length nperseg"))
    starts = 1:(nperseg-noverlap):(Nt-nperseg+1)
    nblocks = length(starts)
    ndof = nc * N
    rankmax = min(ndof, nblocks)
    nr = !compute_modes || isnothing(nmodes) ? min(3, rankmax) : nmodes
    1 <= nr <= rankmax || throw(ArgumentError("nmodes must lie in 1:$rankmax"))

    # View the input as spatial rows and temporal columns, without copying it.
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
    # The full transform ensemble is retained, O(ndof * L * B).
    block = Matrix{ComplexF64}(undef, ndof, nperseg)
    plan = plan_bfft!(block, 2; flags=FFTW.ESTIMATE)
    spectra = Array{ComplexF64}(undef, ndof, nperseg, nblocks)

    for (b, start) in enumerate(starts)
        @views block .= (data[:, start:start+nperseg-1] .- meanprofile) .* transpose(win)
        plan * block
        @views spectra[:, :, b] .= block
    end

    # Convert FFT bin order to signed angular frequencies. The normalisation
    # includes the window energy, number of blocks and conversion from Hz to rad/s.
    bins = [j <= (nperseg-1)÷2 ? j : j-nperseg for j in 0:nperseg-1]
    order = sortperm(bins)
    omega = (2π/(nperseg*dt)) .* bins[order]
    rootweights = sqrt.(repeat(problem.weights, nc))
    pos_idx = findall(>(0), rootweights)
    zero_idx = findall(iszero, rootweights)
    scale = sqrt(dt/(2π*sum(abs2, win)*nblocks))

    energies = Matrix{Float64}(undef, rankmax, nperseg)
    modes = compute_modes ? Array{ComplexF64}(undef, N, nc, nr, nperseg) : nothing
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
