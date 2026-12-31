### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 344bf34b-13e5-4237-bca5-6235d64b5f5f
using Pkg

# ╔═╡ 0bf46dfa-b0de-4dfb-8bc1-15430b9a93d2
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesTuringPluto"))

# ╔═╡ 3ccfbd67-f3db-4e30-8c2a-d2428c549678
begin
	using GLM
	using CairoMakie
	# Support functions, ROS data and Turing.jl
	using RegressionAndOtherStories, Turing, MCMCChains
end

# ╔═╡ bccca0c6-aae2-4f67-a001-8bd8636a0fc9
md"## Getting started: a Regression and Other Stories model with Turing.jl

###### This project will translate the Stan models of the RegressionAndOtherStoriesCmdStanPluto notebooks to Turing.jl, chapter by chapter. The chapter notebooks are not there yet; this notebook shows the pattern they will follow, with the election model of chapter 7."

# ╔═╡ d2608f7f-845f-4743-8142-dc0899de4b42
notebook_layout()

# ╔═╡ 9e68e1bd-9f57-4620-a7a1-3601c870a5bd
md" ###### Incumbent party's vote share and economic growth in US presidential elections (ROS section 7.1)."

# ╔═╡ 26a247f5-1c72-4a3e-b53c-f38169b00bfa
hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)

# ╔═╡ 6a487ab1-5f76-4492-8267-8bcec9d4f163
md" ###### Least squares, for comparison:"

# ╔═╡ 80ae4616-b886-4c7f-a97d-9d62a56d4187
hibbs_lm = lm(@formula(vote ~ growth), hibbs)

# ╔═╡ 0b477a61-298e-44b4-b4fe-a390c2373fa4
md"""###### The Stan model of the CmdStan notebook (`stan7_1`, with rstanarm-like priors):
```stan
data {
	int<lower=1> N;
	vector[N] growth;
	vector[N] vote;
}
parameters {
	real b;
	real a;
	real<lower=0> sigma;
}
model {
	a ~ normal(50, 20);
	b ~ normal(2, 10);
	sigma ~ exponential(1 / sd(vote));
	vote ~ normal(a + b * growth, sigma);
}
```
###### The Turing translation: the `data` block becomes the arguments of the `@model` function and the `model` block its body. Turing takes the constraint `<lower=0>` from the support of the prior of `sigma`. Stan's `exponential` takes a rate, Julia's `Exponential` a scale."""

# ╔═╡ 91b95a38-3384-47ea-9c35-577772c6342f
@model function m7_1(growth, vote)
	a ~ Normal(50, 20)
	b ~ Normal(2, 10)
	sigma ~ Exponential(std(vote))
	for i in eachindex(vote)
		vote[i] ~ Normal(a + b * growth[i], sigma)
	end
end

# ╔═╡ 3dd36c5f-6a8d-40ba-b56e-8dd9fa4e61bd
begin
	chn7_1 = turing_sample(m7_1(hibbs.growth, hibbs.vote); rng = Xoshiro(1))
	turing_summary(chn7_1)
end

# ╔═╡ ad51a0f0-1079-475c-abe3-f60e4bb5058a
sampler_summary(chn7_1)

# ╔═╡ 422949ba-5ecc-49c5-807b-b6c75ee01b6c
begin
	post7_1 = posterior_df(chn7_1)
	ms7_1 = model_summary(post7_1, [:a, :b, :sigma])
end

# ╔═╡ 5df7e2cd-9727-4bb5-a573-12eb4ba736c6
md" ###### Figure 7.2b: the data and the fitted line, with 50 posterior draws (book: 46.3 + 3.0 x)."

# ╔═╡ 102995cc-e4d7-4688-81bd-645981ab73a5
let
	â, b̂ = summary_value(ms7_1, :a, :median), summary_value(ms7_1, :b, :median)
	f = Figure(; size = (650, 450))
	ax = Axis(f[1, 1]; title = "Data and linear fit", xlabel = "Average recent growth in personal income [%]",
		ylabel = "Incumbent party's vote share [%]")
	x = range(extrema(hibbs.growth)...; length = 100)
	for i in 1:50
		lines!(ax, x, post7_1.a[i] .+ post7_1.b[i] .* x; color = (:grey, 0.3))
	end
	scatter!(ax, hibbs.growth, hibbs.vote; color = :black)
	lines!(ax, x, â .+ b̂ .* x; color = :darkred, linewidth = 2)
	text!(ax, 0.5, 45; text = "vote = $(round(â; digits = 1)) + $(round(b̂; digits = 1)) * growth")
	f
end

# ╔═╡ 46ed8a5b-448f-4270-8aa7-fd50e69bd9d6
md" ### Comparison with Stan.

###### The chapter notebooks will end like this: the Stan model of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `ROS_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ d9fb8cc9-5016-41f3-b00a-15e3660b8fc4
stan7_1 = "
data {
	int<lower=1> N;
	vector[N] growth;
	vector[N] vote;
}
parameters {
	real b;
	real a;
	real<lower=0> sigma;
}
model {
	a ~ normal(50, 20);
	b ~ normal(2, 10);
	sigma ~ exponential(1 / sd(vote));  // scaled to the data, as in rstanarm
	vote ~ normal(a + b * growth, sigma);
}";

# ╔═╡ f5ca9916-523f-4cbf-af3d-03b9fb6465ec
# Set to true to fit the Stan model and compare it with the Turing result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable ROS_STAN=true.
compare_stan = get(ENV, "ROS_STAN", "false") == "true"

# ╔═╡ 648f7fca-ffbe-49ab-97d5-9afd6a0dd663
if compare_stan
	using CmdStan
end

# ╔═╡ 763b852d-9b46-49e6-9723-e963fa074682
if compare_stan
	begin
		data = (N = nrow(hibbs), growth = hibbs.growth, vote = hibbs.vote)
		res7_1 = compare_with_stan("m7.1", stan7_1, data, post7_1)
		res7_1.comparison
	end
end

# ╔═╡ c84e91f3-d944-4911-96a0-279c9fc5468f
if compare_stan
	stan_timing = DataFrame([res7_1.timing])
end

# ╔═╡ Cell order:
# ╠═344bf34b-13e5-4237-bca5-6235d64b5f5f
# ╠═0bf46dfa-b0de-4dfb-8bc1-15430b9a93d2
# ╠═3ccfbd67-f3db-4e30-8c2a-d2428c549678
# ╟─bccca0c6-aae2-4f67-a001-8bd8636a0fc9
# ╠═d2608f7f-845f-4743-8142-dc0899de4b42
# ╟─9e68e1bd-9f57-4620-a7a1-3601c870a5bd
# ╠═26a247f5-1c72-4a3e-b53c-f38169b00bfa
# ╟─6a487ab1-5f76-4492-8267-8bcec9d4f163
# ╠═80ae4616-b886-4c7f-a97d-9d62a56d4187
# ╟─0b477a61-298e-44b4-b4fe-a390c2373fa4
# ╠═91b95a38-3384-47ea-9c35-577772c6342f
# ╠═3dd36c5f-6a8d-40ba-b56e-8dd9fa4e61bd
# ╠═ad51a0f0-1079-475c-abe3-f60e4bb5058a
# ╠═422949ba-5ecc-49c5-807b-b6c75ee01b6c
# ╟─5df7e2cd-9727-4bb5-a573-12eb4ba736c6
# ╠═102995cc-e4d7-4688-81bd-645981ab73a5
# ╟─46ed8a5b-448f-4270-8aa7-fd50e69bd9d6
# ╠═d9fb8cc9-5016-41f3-b00a-15e3660b8fc4
# ╠═f5ca9916-523f-4cbf-af3d-03b9fb6465ec
# ╠═648f7fca-ffbe-49ab-97d5-9afd6a0dd663
# ╠═763b852d-9b46-49e6-9723-e963fa074682
# ╠═c84e91f3-d944-4911-96a0-279c9fc5468f
