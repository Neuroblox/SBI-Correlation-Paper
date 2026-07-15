using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using JSON3
using DSP
using StatsBase
using Random

include(joinpath(@__DIR__, "..", "model_training", "coupled_gen_utils.jl"))

const DATA_FILE = joinpath(@__DIR__, "..", "Data", "cncr2_band2_exponential_ic_700.json")
const OUTPUT_FILE = joinpath(@__DIR__, "..", "Figures", "acf_lag_samples_cncr2_band2_exponential_ic_700.json")
const DT = 1.0
const N_TIME = 700
const N_REPLICATES = 100
const LAGS = collect(1:60)

function load_theta_rows(path::AbstractString)
    data = JSON3.read(read(path, String))
    theta = data["theta"]
    return theta
end

function simulate_bandpassed_series(theta::AbstractVector{<:Real}, dt::Real, n_time::Int)
    θ_1, θ_2, σ_1, σ_2, c, noise_1, noise_2, scale = theta

    fetched_data = generate_coupled_real(θ_1, θ_2, σ_1, σ_2, c, dt, n_time + 100)
    ts1 = [state[1] for state in fetched_data.u]
    ts2 = [state[2] for state in fetched_data.u]

    mult_factor = scale .* ts1
    noise_pairs = generate_multivariate_normal_pairs(noise_1, noise_2, length(ts1))
    tsn1 = mult_factor .+ [pair[1] for pair in noise_pairs]
    tsn2 = ts2 .+ [pair[2] for pair in noise_pairs]

    filter_design = digitalfilter(Bandpass(0.01, 0.1), Butterworth(5); fs=1 / 0.72)
    tsn1 = filt(filter_design, tsn1)
    tsn2 = filt(filter_design, tsn2)

    return tsn1, tsn2
end

function collect_lag_samples(theta_rows; n_replicates::Int = N_REPLICATES)
    samples = Dict(string(lag) => Float64[] for lag in LAGS)
    theta_indices = randperm(length(theta_rows))[1:n_replicates]

    for theta_index in theta_indices
        theta = collect(theta_rows[theta_index])
        tsn1, tsn2 = simulate_bandpassed_series(theta, DT, N_TIME)
        acf1 = autocor(tsn1, LAGS)
        acf2 = autocor(tsn2, LAGS)

        for lag in LAGS
            sample_value = (acf1[lag] + acf2[lag]) / 2
            push!(samples[string(lag)], sample_value)
        end
    end

    return samples, theta_indices
end

function main()
    seed = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1
    Random.seed!(seed)
    theta_rows = load_theta_rows(DATA_FILE)
    samples, theta_indices = collect_lag_samples(theta_rows)

    spec = Dict(
        "kind" => "acf_lag_samples",
        "seed" => seed,
        "n_replicates" => N_REPLICATES,
        "theta_indices" => theta_indices,
        "lags" => LAGS,
        "samples" => samples,
    )

    mkpath(dirname(OUTPUT_FILE))
    open(OUTPUT_FILE, "w") do io
        JSON3.write(io, spec)
    end

    println("Seed: ", seed)
    println("Sampled theta indices: ", theta_indices[1:min(length(theta_indices), 10)])
    println("Saved lag sample JSON to: ", OUTPUT_FILE)
end

main()