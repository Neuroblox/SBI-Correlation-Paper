# Generates the datasets needed for the reviewer-requested validation analyses:
#
#   train   -> one training set per scan length (same priors / simulator as the paper model)
#   paired  -> a held-out test set where the SAME ground-truth parameters are simulated
#              at every scan length (used to validate the 1/sqrt(n) posterior contraction)
#
# The simulator reproduces `generate_results_cncr2_band2` from Noisy_coupled_cor_training.jl
# (coupled OU -> gamma scaling -> additive measurement noise -> 5th order Butterworth
# band-pass 0.01-0.1 Hz at TR = 0.8 s -> 7 summary statistics + noiseless correlation),
# but is multi-threaded and takes the total number of time points directly.
#
# Usage (from project root):
#   julia -t auto model_training/generate_validation_sets.jl train  <n_sims> <T1> <T2> ...
#   julia -t auto model_training/generate_validation_sets.jl paired <n_sims> <T1> <T2> ...
#   julia -t auto model_training/generate_validation_sets.jl bench
#   julia -t auto model_training/generate_validation_sets.jl chunk  <n_sims> <T> <outfile>
#   julia -t auto model_training/generate_validation_sets.jl ablation <n_train> <T>
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Distributions
using DSP
using Random

include(joinpath(@__DIR__, "coupled_gen_utils.jl"))

const SAVE_DIR = joinpath(@__DIR__, "..", "Data")
const TR = 0.8

# Same priors as the paper model: θ1, θ2, σ1, σ2, ν (coupling), φ1, φ2 (noise variances), γ
const PRIORS = [
    Uniform(0.01, 1.0),
    Uniform(0.01, 1.0),
    Uniform(0.01, 5.0),
    Uniform(0.01, 5.0),
    Exponential(0.20),
    Uniform(0.01, 2.0),
    Uniform(0.01, 2.0),
    Uniform(-1, 1),
]

const BANDPASS = digitalfilter(Bandpass(0.01, 0.1), Butterworth(5); fs=1/TR)

# Simulate one pair of regions with `n_points` time points and return
# [6 autocorrelations, noisy (Pearson) correlation, noiseless correlation]
function simulate_summary(p, n_points)
    # generate_coupled_real saves n_time + 1 points
    sol = generate_coupled_real(p[1:5]..., 1.0, n_points - 1)
    ts1 = p[8] .* [u[1] for u in sol.u]
    ts2 = [u[2] for u in sol.u]

    tsn1 = filt(BANDPASS, ts1 .+ sqrt(p[6]) .* randn(length(ts1)))
    tsn2 = filt(BANDPASS, ts2 .+ sqrt(p[7]) .* randn(length(ts2)))

    return vcat(
        autocor(tsn1, [1, 5, 10]),
        autocor(tsn2, [1, 5, 10]),
        cor(tsn1, tsn2),
        cor(filt(BANDPASS, ts1), filt(BANDPASS, ts2)),
    )
end

# Extended summary statistics for the summary-statistic ablation:
# [ACF lags 1,2,3,5,10,20 of region 1 | same for region 2 |
#  cross-correlation at lags -10,-5,-1,0,1,5,10 | noiseless correlation]  (20 columns)
const ACF_LAGS_EXT = [1, 2, 3, 5, 10, 20]
const CC_LAGS_EXT = [-10, -5, -1, 0, 1, 5, 10]
function simulate_summary_extended(p, n_points)
    sol = generate_coupled_real(p[1:5]..., 1.0, n_points - 1)
    ts1 = p[8] .* [u[1] for u in sol.u]
    ts2 = [u[2] for u in sol.u]

    tsn1 = filt(BANDPASS, ts1 .+ sqrt(p[6]) .* randn(length(ts1)))
    tsn2 = filt(BANDPASS, ts2 .+ sqrt(p[7]) .* randn(length(ts2)))

    return vcat(
        autocor(tsn1, ACF_LAGS_EXT),
        autocor(tsn2, ACF_LAGS_EXT),
        crosscor(tsn1, tsn2, CC_LAGS_EXT),
        cor(filt(BANDPASS, ts1), filt(BANDPASS, ts2)),
    )
end

function simulate_many(thetas::Matrix{Float64}, n_points; simulator=simulate_summary, n_out=8)
    n = size(thetas, 1)
    x = Matrix{Float64}(undef, n, n_out)
    p = Progress(n; desc="T=$(n_points) ")
    Threads.@threads for i in 1:n
        x[i, :] = simulator(thetas[i, :], n_points)
        next!(p)
    end
    return x
end

sample_thetas(n) = permutedims(reduce(hcat, [rand.(PRIORS) for _ in 1:n]))

function save_set(filename, thetas, x)
    JSON3.write(filename, Dict("theta" => matrix_to_vector_of_vectors(thetas),
                               "x" => matrix_to_vector_of_vectors(x)))
    println("Saved $(size(x, 1)) simulations to $filename")
end

function main()
    mode = ARGS[1]
    mkpath(SAVE_DIR)
    if mode == "bench"
        thetas = sample_thetas(2000)
        for T in (91, 730, 2920)
            simulate_many(thetas[1:50, :], T)
            t = @elapsed simulate_many(thetas, T)
            println("T=$T: $(round(1000t / 2000, digits=3)) ms/sim with $(Threads.nthreads()) threads")
        end
        return
    end

    n_sims = parse(Int, ARGS[2])
    if mode == "chunk"
        # One piece of a training set, written to an explicit file. Used by generate_long_sets.py,
        # which runs chunks in separate processes with a timeout: for long scans the adaptive
        # SKenCarp solve very occasionally never returns for a single parameter draw.
        thetas = sample_thetas(n_sims)
        save_set(ARGS[4], thetas, simulate_many(thetas, parse(Int, ARGS[3])))
        return
    end
    if mode == "ablation"
        # ablation <n_train> <T>: training + 2000 held-out simulations with extended statistics
        T = parse(Int, ARGS[3])
        for (name, n) in (("ablation_test_$(T)", 2000), ("ablation_$(T)", n_sims))
            thetas = sample_thetas(n)
            x = simulate_many(thetas, T; simulator=simulate_summary_extended, n_out=20)
            save_set(joinpath(SAVE_DIR, "cncr2_band2_$(name).json"), thetas, x)
        end
        return
    end
    lengths = parse.(Int, ARGS[3:end])
    if mode == "train"
        for T in lengths
            thetas = sample_thetas(n_sims)
            save_set(joinpath(SAVE_DIR, "cncr2_band2_scaling_$(T).json"), thetas, simulate_many(thetas, T))
        end
    elseif mode == "paired"
        Random.seed!(20261114)
        thetas = sample_thetas(n_sims)
        for T in lengths
            save_set(joinpath(SAVE_DIR, "cncr2_band2_scaling_test_$(T).json"), thetas, simulate_many(thetas, T))
        end
    else
        error("Unknown mode $mode")
    end
end

main()
