using DifferentialEquations
using StochasticDiffEq
using Distributions
using FileIO, JLD2
using StatsBase
using ProgressMeter
using JSON3

function generate_coupled_OU!(du, u, p, t)
    du[1] = -p[1]*u[1] + p[5]*(u[2] - u[1])
    du[2] = -p[2]*u[2] + p[5]*(u[1] - u[2])
end


function generate_coupled_OU_σ!(du, u, p, t)
    du[1] = p[3]
    du[2] = p[4]
end




function generate_multivariate_normal_pairs(noise_1, noise_2, num_pairs)
    # Define the covariance matrix
    Σ = [noise_1 0.0; 0.0 noise_2]
    
    # Define the mean vector
    μ = [0.0, 0.0]
    
    # Create the multivariate normal distribution
    mvn = MvNormal(μ, Σ)
    
    # Generate the pairs
    pairs = rand(mvn, num_pairs)

    # Convert to list of lists
    list_of_lists = [pairs[:, i] for i in 1:num_pairs]
    
    return list_of_lists
end

#This is code for testing purposes (comented out)

#prob_sde_lorenz = SDEProblem(generate_coupled_OU!, generate_coupled_OU_σ!, [1.0, 0.0], (1.0, 10.0) ,[1.0, 1.0, 1.0, 1.0, 1.0])

#sol = solve(prob_sde_lorenz, saveat=dt)

#flattened_sol = vcat([i[1] for i in sol.u], [i[2] for i in sol.u])

function generate_coupled_real(θ_1, θ_2, σ_1, σ_2, c, dt, n_time)

    #generate the initial conditions
    i1 = σ_1/(2*θ_1)^0.5 * randn()
    i2 = σ_2/(2*θ_2)^0.5 * randn()

    prob_sde_cou = SDEProblem(generate_coupled_OU!, generate_coupled_OU_σ!, [i1, i1], (0.0, n_time) ,[θ_1, θ_2, σ_1, σ_2, c])
    return solve(prob_sde_cou, SKenCarp(), saveat=dt)

end


function generate_coupled_real_noisy(θ_1, θ_2, σ_1, σ_2, c, noise_1, noise_2, dt, n_time)

    prob_sde_cou = SDEProblem(generate_coupled_OU!, generate_coupled_OU_σ!, [1.0, 0.0], (0.0, n_time) ,[θ_1, θ_2, σ_1, σ_2, c])
    solution = solve(prob_sde_cou, saveat=dt)
    return solution.u .+ generate_multivariate_normal_pairs(noise_1, noise_2, length(solution.u))

end

function generate_results_cou(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 1807
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress Threads.@threads for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors..., dt, n_time)
        #summary = summary_statistics_cou(fetched_data)
        summary = vcat([i[1] for i in sol.u], [i[2] for i in sol.u])
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end

#Generate summary statistic data (Chosen specificly for this task)
function generate_results_cou_summary(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 12
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors..., dt, n_time)
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]

        #summary = summary_statistics_cou(fetched_data)
        summary = vcat(autocor(ts1, [1, 40, 80]), autocor(ts2, [1, 40, 80]), cor(ts1, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end


function generate_results_coun_summary(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 14
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real_noisy(sample_priors..., dt, n_time)
        ts1 = [i[1] for i in fetched_data]
        ts2 = [i[2] for i in fetched_data]

        #summary = summary_statistics_cou(fetched_data)
        summary = vcat(autocor(ts1, [1, 40, 80]), autocor(ts2, [1, 40, 80]), cor(ts1, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end



function matrix_to_vector_of_vectors(matrix::Matrix)
    return [matrix[i, :] for i in 1:size(matrix, 1)]
end


function generate_unique_filename(filename)
    base, ext = splitext(filename)
    counter = 1
    new_filename = filename
    while isfile(new_filename)
        new_filename = "$(base)_$(counter)$(ext)"
        counter += 1
    end
    return new_filename
end

#= Depreciated
function process_and_save(priors, sim_num, filename)
    if isfile(filename)
        filename = generate_unique_filename(filename)
        println("File already exists. Saving to $filename instead.")
    end

    results = generate_results_cou_summary(priors, 0.01, 700, sim_num)
    x = matrix_to_vector_of_vectors(results[:, 6:end])
    theta = matrix_to_vector_of_vectors(results[:, 1:5])
    transfer_data = Dict("theta" => theta, "x" => x)
    JSON3.write(filename, transfer_data)
end
=#

#Not fully implemented in the testing faze currently
function process_and_save(priors, sim_num, filename, processing_function::Function, dt=0.01, n_time=700)
    if isfile(filename)
        filename = generate_unique_filename(filename)
        println("File already exists. Saving to $filename instead.")
    end
    
    n_parameters = length(priors)

    results = processing_function(priors, dt, n_time, sim_num)
    x = matrix_to_vector_of_vectors(results[:, n_parameters+1:end])
    theta = matrix_to_vector_of_vectors(results[:, 1:n_parameters])
    transfer_data = Dict("theta" => theta, "x" => x)
    JSON3.write(filename, transfer_data)
end