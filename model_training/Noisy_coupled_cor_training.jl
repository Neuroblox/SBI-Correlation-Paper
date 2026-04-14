# This file simple generates the training ata to go fro,m the latent space all the way to the correlational value through the coupled system
using Pkg
Pkg.activate(".")
using Distributions

include("./coupled_gen_utils.jl")

function generate_results_cou_summary(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 8
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]

        summary = vcat(cor(ts1, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end

function generate_results_coun_summary(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 15
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]
        tsn1 = [i[1] .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in fetched_data.u]
        tsn2 = [i[2] .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in fetched_data.u]

        summary = vcat(autocor(tsn1, [1, 40, 80]), autocor(tsn2, [1, 40, 80]), cor(tsn1, tsn2), cor(ts1, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end

function generate_results_cncr(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 15
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]
        tsn1 = [i[1] .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in fetched_data.u]
        tsn2 = [i[2] .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in fetched_data.u]

        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(ts1, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end


function generate_results_cncr2(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]


        #add another factor to fix the negative correlation issue
        mult_factor = sample_priors[8] .* ts1

        tsn1 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
        tsn2 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]


        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(mult_factor, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end


using DSP
function generate_results_cncr2_band(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]


        #add another factor to fix the negative correlation issue
        mult_factor = sample_priors[8] .* ts1

        tsn1 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
        tsn2 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]
        
        # add a bandpass filter using DSP 5th order butterworth filter from 0.01 to 0.1hz, sampling rate is 0.8
        responsetype = Bandpass(0.01, 0.1)
        designmethod = Butterworth(5)
        tsn1 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn1)
        tsn2 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn2)




        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(mult_factor, ts2))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end


function generate_results_cncr2_band2(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time + 100)
        
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]


        #add another factor to fix the negative correlation issue
        mult_factor = sample_priors[8] .* ts1

        tsn1 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
        tsn2 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]
        
        # add a bandpass filter using DSP 5th order butterworth filter from 0.01 to 0.1hz, sampling rate is 0.8
        responsetype = Bandpass(0.01, 0.1)
        designmethod = Butterworth(5)
        tsn1 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn1)
        tsn2 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn2)




        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(filt(digitalfilter(responsetype, designmethod; fs=1/0.8), mult_factor), filt(digitalfilter(responsetype, designmethod; fs=1/0.8), ts2)))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end


function generate_results_cncr2_band2_hcp(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time + 100)
        
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]


        #add another factor to fix the negative correlation issue
        mult_factor = sample_priors[8] .* ts1

        tsn1 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
        tsn2 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]
        
        # add a bandpass filter using DSP 5th order butterworth filter from 0.01 to 0.1hz, sampling rate is 0.8
        responsetype = Bandpass(0.01, 0.1)
        designmethod = Butterworth(5)
        tsn1 = filt(digitalfilter(responsetype, designmethod; fs=1/0.72), tsn1)
        tsn2 = filt(digitalfilter(responsetype, designmethod; fs=1/0.72), tsn2)

        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(filt(digitalfilter(responsetype, designmethod; fs=1/0.72), mult_factor), filt(digitalfilter(responsetype, designmethod; fs=1/0.72), ts2)))
        results[i, :] = [sample_priors..., summary...]
    end
    
    return results
end

function generate_results_cncr2_band2_short(priors, dt, n_time, num_iterations)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, num_iterations, num_elements_per_vector)
    
    # Run the simulation num_iterations times
    @showprogress for i in 1:num_iterations
        sample_priors = rand.(priors)
        fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
        
        ts1 = [i[1] for i in fetched_data.u]
        ts2 = [i[2] for i in fetched_data.u]


        #add another factor to fix the negative correlation issue
        mult_factor = sample_priors[8] .* ts1

        tsn1 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
        tsn2 = [i .+  generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]
        
        # add a bandpass filter using DSP 5th order butterworth filter from 0.01 to 0.1hz, sampling rate is 0.8
        responsetype = Bandpass(0.01, 0.1)
        designmethod = Butterworth(5)
        tsn1 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn1)[end-29:end]
        tsn2 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn2)[end-29:end]

        # Demean tsn1 and tsn2
        tsn1 = tsn1 .- mean(tsn1)
        tsn2 = tsn2 .- mean(tsn2)

        # Normalize variance (make variance = 1)
        tsn1 = tsn1 ./ std(tsn1)
        tsn2 = tsn2 ./ std(tsn2)


        summary = vcat(autocor(tsn1, [1, 5, 10]), autocor(tsn2, [1, 5, 10]), cor(tsn1, tsn2), cor(filt(digitalfilter(responsetype, designmethod; fs=1/0.8), mult_factor), filt(digitalfilter(responsetype, designmethod; fs=1/0.8), ts2)))
        results[i, :] = [sample_priors..., summary...]

    end
    
    return results
end


#Simple plotting version for validation purposes
using Plots

function generate_results_cncr2_band2_short_plotting(priors, dt, n_time)
    num_elements_per_vector = 16
    
    # Preallocate matrix for results
    results = Matrix{Float64}(undef, 1, num_elements_per_vector)  # Only 1 iteration
    
    # Run the simulation for 1 iteration
    sample_priors = rand.(priors)
    fetched_data = generate_coupled_real(sample_priors[1:5]..., dt, n_time)
    
    ts1 = [i[1] for i in fetched_data.u]
    ts2 = [i[2] for i in fetched_data.u]

    # Add another factor to fix the negative correlation issue
    mult_factor = sample_priors[8] .* ts1

    tsn1 = [i .+ generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][1] for i in mult_factor]
    tsn2 = [i .+ generate_multivariate_normal_pairs(sample_priors[6], sample_priors[7], 1)[1][2] for i in ts2]
    
    # Add a bandpass filter using DSP 5th order Butterworth filter from 0.01 to 0.1 Hz, sampling rate is 0.8
    responsetype = Bandpass(0.01, 0.1)
    designmethod = Butterworth(5)
    tsn1 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn1)[end-29:end]
    tsn2 = filt(digitalfilter(responsetype, designmethod; fs=1/0.8), tsn2)[end-29:end]

    # Demean tsn1 and tsn2
    tsn1 = tsn1 .- mean(tsn1)
    tsn2 = tsn2 .- mean(tsn2)

    # Normalize variance (make variance = 1)
    tsn1 = tsn1 ./ std(tsn1)
    tsn2 = tsn2 ./ std(tsn2)

    # Plot tsn1 and tsn2
    plot(tsn1, label="tsn1", color=:blue, xlabel="Time", ylabel="Value", title="Filtered and Normalized Time Series")
    plot!(tsn2, label="tsn2", color=:red)

end

#example script to run the data generation and save it as json, make sure to change the path to where you want to save it
save_dir = "./"  # Replace with your actual base directory
priors = [Uniform(0.01, 1.0), Uniform(0.01, 1.0), Uniform(0.01,5.0), Uniform(0.01,5.0), Exponential(0.20), Uniform(0.01, 2.0), Uniform(0.01, 2.0), Uniform(-1,1)]
process_and_save(priors, 1000, joinpath(save_dir, "cncr2_band2_exponential_ic_811.json"), generate_results_cncr2_band2_hcp, 1.0, 811)