using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Distributions

include(joinpath(@__DIR__, "Noisy_coupled_cor_training.jl"))

const SAMPLE_COUNT = 500000
const LENGTHS = (70, 140, 350, 700, 1400)
const SAVE_DIR = joinpath(@__DIR__, "..", "Data")

mkpath(SAVE_DIR)

priors = [
    Uniform(0.01, 1.0),
    Uniform(0.01, 1.0),
    Uniform(0.01, 5.0),
    Uniform(0.01, 5.0),
    Exponential(0.20),
    Uniform(0.01, 2.0),
    Uniform(0.01, 2.0),
    Uniform(-1, 1),
]

for n_time in LENGTHS
    output_file = joinpath(SAVE_DIR, "cncr2_band2_exponential_ic_$(n_time).json")
    process_and_save(priors, SAMPLE_COUNT, output_file, generate_results_cncr2_band2_hcp, 1.0, n_time)
end