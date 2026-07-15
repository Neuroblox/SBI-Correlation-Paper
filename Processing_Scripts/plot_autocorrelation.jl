using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using JSON3
using DSP
using StatsBase

include(joinpath(@__DIR__, "..", "model_training", "coupled_gen_utils.jl"))

const DATA_FILE = joinpath(@__DIR__, "..", "Data", "cncr2_band2_exponential_ic_700.json")
const FIGURE_FILE = joinpath(@__DIR__, "..", "Figures", "autocorrelation_cncr2_band2_exponential_ic_700.png")
const SPEC_FILE = replace(FIGURE_FILE, ".png" => ".json")
const RENDERER_FILE = joinpath(@__DIR__, "acf_plotting.py")
const DT = 1.0
const N_TIME = 700
const DEFAULT_THETA_INDICES = [1, 2, 3, 4]
const HIGHLIGHT_LAGS = [1, 5, 10]

function write_plot_spec(path::AbstractString, panels)
    spec = Dict(
        "kind" => "autocorrelation",
        "output" => FIGURE_FILE,
        "show" => false,
        "panels" => panels,
    )

    open(path, "w") do io
        JSON3.write(io, spec)
    end
end

function load_theta_row(path::AbstractString, sample_index::Int)
    data = JSON3.read(read(path, String))
    theta = data["theta"]
    return collect(theta[sample_index])
end

function parse_theta_indices(args)
    if isempty(args)
        return DEFAULT_THETA_INDICES
    end

    theta_indices = parse.(Int, args)
    if length(theta_indices) != 4
        error("Expected exactly 4 theta indices, got $(length(theta_indices)).")
    end

    return theta_indices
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

function main()
    lag_values = collect(1:60)
    theta_indices = parse_theta_indices(ARGS)

    panels = Dict[]
    for (series_index, theta_index) in enumerate(theta_indices)
        theta = load_theta_row(DATA_FILE, theta_index)
        tsn1, tsn2 = simulate_bandpassed_series(theta, DT, N_TIME)
        acf_values = autocor(tsn1, lag_values)

        push!(panels, Dict(
            "title" => "Simulation $(series_index) (theta $(theta_index)) autocorrelation",
            "x" => collect(lag_values),
            "xlim" => [minimum(lag_values), maximum(lag_values)],
            "highlight_lags" => HIGHLIGHT_LAGS,
            "series" => [Dict(
                "y" => collect(acf_values),
                "label" => "ACF",
                "color" => "darkorange",
                "scatter_color" => "red",
            )],
        ))
    end

    mkpath(dirname(FIGURE_FILE))
    write_plot_spec(SPEC_FILE, panels)
    run(`python $(RENDERER_FILE) --spec $(SPEC_FILE)`)

    println("Loaded theta rows: ", theta_indices)
    println("Saved plot spec to: ", SPEC_FILE)
    println("Saved autocorrelation plot to: ", FIGURE_FILE)
end

main()