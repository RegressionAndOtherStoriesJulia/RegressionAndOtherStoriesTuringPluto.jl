### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 0b4e4370-a36b-4b13-988a-8a493d7c0c92
using Pkg

# ╔═╡ 3cfab94c-445e-4e13-aad3-237507d70c11
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesTuringPluto"))

# ╔═╡ 17d04da5-7ed6-4073-a271-c194790374a7
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStories, Turing, MCMCChains
end

# ╔═╡ a513ff03-f3ed-47b8-9a60-50c6e3cff604
md"## See chapter 10 in Regression and Other Stories.

###### This notebook covers sections 10.6 to 10.9. Notebook 10.01 covers sections 10.1 to 10.5.

###### The Stan models of the RegressionAndOtherStoriesCmdStanPluto notebook, translated to Turing.jl. The Stan versions are compared with the translations at the end of the notebook."

# ╔═╡ c79e2b51-2620-45bd-b998-40e8dbc65b48
md" ###### Widen the notebook."

# ╔═╡ 86d9a6d3-7b8c-400c-a721-6f9bb3ba26c1
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 2000px;
    	padding-left: max(160px, 10%);
    	padding-right: max(160px, 10%);
	}
</style>
"""

# ╔═╡ e8fdfb3a-b1ce-481a-ab30-19dbbdb0d18e
md" ###### All fits in this notebook use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output."

# ╔═╡ 9d02543c-0c9f-46fa-90c9-2c36657b101f
stan10_lm = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	vector[N] y;
}
transformed data {
	real my = mean(y);
	real sy = sd(y);
	vector[K] mx;
	vector[K] sx;
	for (k in 1:K) {
		mx[k] = mean(col(X, k));
		sx[k] = sd(col(X, k));
	}
}
parameters {
	real alpha;
	vector[K] beta;
	real<lower=0> sigma;
}
model {
	// rstanarm's default priors; the intercept prior applies at the means of the predictors
	target += normal_lpdf(alpha + dot_product(mx, beta) | my, 2.5 * sy);
	beta ~ normal(0, 2.5 * sy ./ sx);
	sigma ~ exponential(1 / sy);
	y ~ normal(alpha + X * beta, sigma);
}";

# ╔═╡ c8a48062-c8a7-4fc1-954a-678e4d1604b2
# rstanarm's default priors, as in the Stan program: normal(mean(y), 2.5 sd(y)) on the intercept at the means of the predictors, normal(0, 2.5 sd(y) / sd(x)) on the coefficients and exponential(1 / sd(y)) on sigma.
@model function lm_model(X, y, mx, sx, my, sy)
	K = size(X, 2)
	alpha ~ Turing.Flat()
	beta ~ MvNormal(zeros(K), Diagonal((2.5sy ./ sx) .^ 2))
	sigma ~ Exponential(sy)
	Turing.@addlogprob! logpdf(Normal(my, 2.5sy), alpha + mx' * beta)
	y ~ MvNormal(alpha .+ X * beta, sigma^2 * I)
end;

# ╔═╡ f983369a-8e1e-4c69-a785-078b737d0414
function lm_draws(X, y; seed = nothing)
	m = lm_model(X, y, vec(mean(X; dims = 1)), vec(std(X; dims = 1)), mean(y), std(y))
	post = posterior_df(turing_sample(m; rng = Xoshiro(something(seed, 1))))
	post
end

# ╔═╡ a65df8e9-e1ed-4ef2-bee0-566f1be7897d
function fit_lm(df, y::Symbol, xs::Vector{Symbol})
	X = Matrix{Float64}(df[:, xs])
	post = lm_draws(X, Float64.(df[:, y]))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars))
end

# ╔═╡ a42b60fe-9d6c-49b3-ac01-f9b1b7467074
md" ### 10.6 Example: uncertainty in predicting congressional elections."

# ╔═╡ f4ea6eb8-4802-4a97-886d-ecca57a1adfb
congress = CSV.read(ros_datadir("Congress", "congress.csv"), DataFrame)

# ╔═╡ e21b65a9-2763-4218-ab65-a87a47455ab5
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Congressional elections in 1988", xlabel="Democratic share of the two-party vote")
	hist!(ax, congress.v88; bins=0:0.05:1, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	f
end

# ╔═╡ 9ab7c84f-5cd9-403a-8ad1-2440a06d854e
let
	jit(v) = v == 0 || v == 1 ? v + rand(Uniform(-0.02, 0.02)) : v
	f = Figure(; size=default_figure_resolution)
	contested88 = 0 .< congress.v88 .< 1
	for (i, (title, x, y, rows, xl, yl)) in enumerate([
			("Raw data", jit.(congress.v86), jit.(congress.v88), trues(nrow(congress)),
				"Democratic vote share in 1986", "Democratic vote share in 1988"),
			("Adjusted data", congress.v86_adj, congress.v88_adj, contested88,
				"Adjusted Dem. vote share in 1986", "Adjusted Dem. vote share in 1988")])
		ax = Axis(f[1, i]; title, xlabel=xl, ylabel=yl)
		limits!(ax, -0.05, 1.05, -0.05, 1.05)
		lines!(ax, [0, 1], [0, 1]; color=:grey)
		for (inc, marker, label) in [(-1, :xcross, "Republican incumbent"), (1, :circle, "Democratic incumbent"),
				(0, :circle, "Open seat")]
			sel = rows .& (congress.inc88 .== inc)
			if inc == 0
				scatter!(ax, x[sel], y[sel]; marker, color=:white, strokecolor=:black, strokewidth=1, markersize=7, label)
			else
				scatter!(ax, x[sel], y[sel]; marker, color=:black, markersize=6, label)
			end
		end
		i == 1 && axislegend(ax; position=:lt)
	end
	f
end

# ╔═╡ 1f47c25c-bad4-468e-b75e-7e181e40c305
data88 = DataFrame(vote = congress.v88_adj, past_vote = congress.v86_adj, inc = congress.inc88);

# ╔═╡ 14196040-1d8f-46c9-af68-c906ead2d19a
fit88 = fit_lm(data88, :vote, [:past_vote, :inc]);

# ╔═╡ 925a8d98-ddda-43b9-97ed-8051be0a474d
fit88.ms

# ╔═╡ f01566dc-fc81-4eb9-bfcf-c4934c516ee3
md" ###### Predict 1990 from 1988 for each of the 4000 draws, and count the districts the Democrats win:"

# ╔═╡ 83a0cc13-6a1b-482a-abfc-1339d013a908
pred90 = let
	(; Intercept, past_vote, inc, sigma) = fit88.post
	μ = Intercept .+ past_vote .* congress.v88_adj' .+ inc .* congress.inc90'
	μ .+ sigma .* randn(size(μ))
end;

# ╔═╡ 3807ce88-a2a8-4002-ba90-08f9b02d23c7
dems_pred = vec(sum(pred90 .> 0.5; dims=2));

# ╔═╡ 4347c6f0-d1cb-4cb4-b151-53f3266f0df3
md" ###### The table of figure 10.7: simulated parameters, predictions for three districts, and the number of Democratic wins."

# ╔═╡ 89666c94-4d7c-429a-b2e3-b528cf3f3cbd
let
	p = fit88.post
	cols = (sigma = p.sigma, b0 = p.Intercept, b1 = p.past_vote, b2 = p.inc,
		y1 = pred90[:, 1], y2 = pred90[:, 2], y435 = pred90[:, 435], dems = dems_pred)
	rows = [1, 2, length(dems_pred)]
	df = DataFrame(sim = string.(rows))
	for (k, v) in pairs(cols)
		df[!, k] = Float64.(v[rows])
	end
	for (name, f) in [("median", median), ("mean", mean), ("sd", std)]
		push!(df, (name, [f(v) for v in values(cols)]...))
	end
	transform(df, names(df, Float64) .=> (v -> round.(v; digits=3)); renamecols=false)
end

# ╔═╡ c27b101c-e1c8-463b-b152-1f589105c262
(predicted_mean = mean(dems_pred), predicted_sd = std(dems_pred), actual_1990 = sum(congress.v90 .> 0.5))

# ╔═╡ 3815df45-0def-4588-8415-5c9dec40d01e
md" ### 10.7 Mathematical notation and statistical inference.

###### With k coefficients, the residual standard deviation is estimated as σ̂ = √(RSS/(n−k)). For the kid IQ model with both predictors (k = 3):"

# ╔═╡ 5c1b0be0-bdef-4fad-a54a-c29cca54df93
let
	kidiq = CSV.read(ros_datadir("KidIQ", "kidiq.csv"), DataFrame)
	X = [ones(nrow(kidiq)) kidiq.mom_hs kidiq.mom_iq]
	y = kidiq.kid_score
	β̂ = X \ y
	n, k = size(X)
	(beta_hat = β̂, sigma_hat = sqrt(sum((y .- X * β̂) .^ 2) / (n - k)))
end

# ╔═╡ 7cfaf7ff-e03b-40ba-ac50-78033b7b919a
md" ### 10.8 Weighted regression.

###### Weighted least squares minimizes Σ wᵢ (yᵢ − Xᵢβ)², with β̂ = (XᵀWX)⁻¹XᵀWy. The book has no worked example in this section."

# ╔═╡ f03bbc1c-55d9-45e7-8a89-c5765de445d4
md" ### 10.9 Fitting the same model to many datasets.

###### Party identification (1-7) regressed on ideology, race, age group, education, sex and income, fitted separately for each presidential election year from 1972 to 2000."

# ╔═╡ 831088f3-da5f-40fd-819e-c112d07f5571
nes = let
	df = CSV.read(ros_datadir("NES", "nes.csv"), DataFrame; missingstring="NA")
	df = dropmissing(df[:, [:year, :partyid7, :real_ideo, :race_adj, :age_discrete, :educ1, :female, :income]])
	df.age_30_44 = Float64.(df.age_discrete .== 2)
	df.age_45_64 = Float64.(df.age_discrete .== 3)
	df.age_65_up = Float64.(df.age_discrete .== 4)
	df
end;

# ╔═╡ 3e848092-7511-4194-beb1-44a031495d6e
nes_predictors = [:real_ideo, :race_adj, :age_30_44, :age_45_64, :age_65_up, :educ1, :female, :income];

# ╔═╡ ce49fcee-2871-4ad0-a498-3fef21631e8c
nes_coefs = let
	rows = []
	for yr in 1972:4:2000
		ms = fit_lm(nes[nes.year .== yr, :], :partyid7, nes_predictors).ms
		for r in eachrow(ms)
			r.parameters == "sigma" && continue
			push!(rows, (year = yr, coef = r.parameters, median = r.median, mad_sd = r.mad_sd))
		end
	end
	DataFrame(rows)
end

# ╔═╡ e72a503e-5182-40b4-8748-e30bfc6001d5
let
	titles = Dict("Intercept" => "Intercept", "real_ideo" => "Ideology", "race_adj" => "Black",
		"age_30_44" => "Age_30_44", "age_45_64" => "Age_45_64", "age_65_up" => "Age_65_up",
		"educ1" => "Education", "female" => "Female", "income" => "Income")
	order = ["Intercept"; string.(nes_predictors)]
	f = Figure(; size=(1300, 550))
	for (k, name) in enumerate(order)
		d = nes_coefs[nes_coefs.coef .== name, :]
		ax = Axis(f[(k - 1) ÷ 5 + 1, (k - 1) % 5 + 1]; title=titles[name], ylabel="Coefficient", xticks=[1972, 1986, 2000])
		hlines!(ax, [0]; color=:grey, linestyle=:dash)
		rangebars!(ax, d.year, d.median .- 0.67 .* d.mad_sd, d.median .+ 0.67 .* d.mad_sd; color=:black)
		scatter!(ax, d.year, d.median; color=:black, markersize=6)
	end
	f
end

# ╔═╡ 6bffec74-28de-43bd-a922-be76783a80fe
md" ## Comparison with Stan.\n\n###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, next to the Turing results: `z` is the difference of the posterior means in units of Stan's posterior sd. Set `ROS_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 7f063cd8-dfc5-4c5e-82d5-b7be78285849
# Set to true to fit the Stan models and compare them with the translations
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable ROS_STAN=true.
compare_stan = get(ENV, "ROS_STAN", "false") == "true"

# ╔═╡ 5f1731ef-6332-418e-8629-b9a9dc25c05c
if compare_stan
	using CmdStan
end

# ╔═╡ abf6c92f-1a66-4cba-a8a7-310235e15456
if compare_stan
	# fit_lm renames alpha and beta.k after the predictors; Stan's names back, for the comparison
	function compare_fit(name, prog, df, y, xs, fit; extra = (;))
		X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
		post = rename(fit.post, ["Intercept" => "alpha"; [string(xs[k]) => "beta.$k" for k in eachindex(xs)]])
		yv = eltype(df[:, y]) <: Integer && occursin("int", prog) ? Int.(df[:, y]) : Float64.(df[:, y])
		data = merge((N = size(X, 1), K = size(X, 2), X = X, y = yv), extra)
		compare_with_stan(name, prog, data, post; params = intersect(Symbol.(names(post)), [:alpha, :sigma, Symbol.("beta.", 1:size(X, 2))...]))
	end
end

# ╔═╡ 4214759b-75c0-469a-9d0a-42f399b136d3
if compare_stan
	res10_88 = compare_fit("fit88", stan10_lm, data88, :vote, [:past_vote, :inc], fit88)
	res10_88.comparison
end

# ╔═╡ 3e4dc0c0-cff9-41bc-8ced-34bba27f783e
if compare_stan
	stan_comparison = vcat([r.comparison for r in (res10_88,)]...)
end

# ╔═╡ dd8fb3ee-4fee-4e6a-abec-5b62b4344ccf
if compare_stan
	stan_timing = DataFrame([r.timing for r in (res10_88,)])
end

# ╔═╡ Cell order:
# ╠═0b4e4370-a36b-4b13-988a-8a493d7c0c92
# ╠═3cfab94c-445e-4e13-aad3-237507d70c11
# ╠═17d04da5-7ed6-4073-a271-c194790374a7
# ╟─a513ff03-f3ed-47b8-9a60-50c6e3cff604
# ╟─c79e2b51-2620-45bd-b998-40e8dbc65b48
# ╟─86d9a6d3-7b8c-400c-a721-6f9bb3ba26c1
# ╟─e8fdfb3a-b1ce-481a-ab30-19dbbdb0d18e
# ╠═9d02543c-0c9f-46fa-90c9-2c36657b101f
# ╠═c8a48062-c8a7-4fc1-954a-678e4d1604b2
# ╠═f983369a-8e1e-4c69-a785-078b737d0414
# ╠═a65df8e9-e1ed-4ef2-bee0-566f1be7897d
# ╟─a42b60fe-9d6c-49b3-ac01-f9b1b7467074
# ╠═f4ea6eb8-4802-4a97-886d-ecca57a1adfb
# ╠═e21b65a9-2763-4218-ab65-a87a47455ab5
# ╠═9ab7c84f-5cd9-403a-8ad1-2440a06d854e
# ╠═1f47c25c-bad4-468e-b75e-7e181e40c305
# ╠═14196040-1d8f-46c9-af68-c906ead2d19a
# ╠═925a8d98-ddda-43b9-97ed-8051be0a474d
# ╟─f01566dc-fc81-4eb9-bfcf-c4934c516ee3
# ╠═83a0cc13-6a1b-482a-abfc-1339d013a908
# ╠═3807ce88-a2a8-4002-ba90-08f9b02d23c7
# ╟─4347c6f0-d1cb-4cb4-b151-53f3266f0df3
# ╠═89666c94-4d7c-429a-b2e3-b528cf3f3cbd
# ╠═c27b101c-e1c8-463b-b152-1f589105c262
# ╟─3815df45-0def-4588-8415-5c9dec40d01e
# ╠═5c1b0be0-bdef-4fad-a54a-c29cca54df93
# ╟─7cfaf7ff-e03b-40ba-ac50-78033b7b919a
# ╟─f03bbc1c-55d9-45e7-8a89-c5765de445d4
# ╠═831088f3-da5f-40fd-819e-c112d07f5571
# ╠═3e848092-7511-4194-beb1-44a031495d6e
# ╠═ce49fcee-2871-4ad0-a498-3fef21631e8c
# ╠═e72a503e-5182-40b4-8748-e30bfc6001d5
# ╟─6bffec74-28de-43bd-a922-be76783a80fe
# ╠═7f063cd8-dfc5-4c5e-82d5-b7be78285849
# ╠═5f1731ef-6332-418e-8629-b9a9dc25c05c
# ╠═abf6c92f-1a66-4cba-a8a7-310235e15456
# ╠═4214759b-75c0-469a-9d0a-42f399b136d3
# ╠═3e4dc0c0-cff9-41bc-8ced-34bba27f783e
# ╠═dd8fb3ee-4fee-4e6a-abec-5b62b4344ccf
