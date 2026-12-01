# Causal Inference Benchmark for LLM Agents: Survival Analysis, Difference-in-Differences, Treatment Effect Heterogeneity and Mixed Models, Tested on Six Gemini Models

[![CI](https://github.com/anandapurva55/antimicrobial-stewardship-causal-inference-llm-agent-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/anandapurva55/antimicrobial-stewardship-causal-inference-llm-agent-benchmark/actions/workflows/ci.yml)
[![Python](docs/images/badges/python.svg)](requirements.txt)
![pandas](docs/images/badges/pandas.svg)
![NumPy](docs/images/badges/numpy.svg)
![SciPy](docs/images/badges/scipy.svg)
![statsmodels](docs/images/badges/statsmodels.svg)
![lifelines](docs/images/badges/lifelines.svg)
![linearmodels](docs/images/badges/linearmodels.svg)
![scikit-learn](docs/images/badges/scikit-learn.svg)
![matplotlib](docs/images/badges/matplotlib.svg)
![Gemini API](docs/images/badges/gemini.svg)
![Jupyter](docs/images/badges/jupyter.svg)
![GitHub Actions](docs/images/badges/github-actions.svg)
![pytest](docs/images/badges/pytest.svg)
![Tests](docs/images/badges/tests.svg)
![LLMs compared](docs/images/badges/models.svg)
![Synthetic data](docs/images/badges/synthetic.svg)
![License](docs/images/badges/license.svg)

## Executive summary

An **antimicrobial stewardship program** is a set of hospital rules for how antibiotics are prescribed. Its aim is to avoid antibiotic use that patients do not need. Judging whether a program works is hard, because each hospital chooses whether and when to adopt it, and early adopters can differ from the other hospitals. A simple before-and-after comparison can give the wrong answer.

This project measures how well **AI models** can do this analysis on their own. Each model receives a description of the hospital data and the task, writes its own **Python** code, runs it, fixes its own errors and reports its results. Automated tests then check those results.

The dataset covers **11,830 hospital admissions** from **15 hospitals** between **2017 and 2022**, with patient age, illness severity, infection type, ward, days on antibiotics, time to improvement and length of stay. It is **synthetic**, so the true effect of the program is known. A reference solution written for this project, the **golden solution**, answers four questions:

| Question | Method |
|---|---|
| Do patients improve sooner under the program? | **Survival analysis** (Kaplan-Meier and Cox models) |
| How many days of antibiotics does the program save? | **Difference-in-differences** (Callaway-Sant'Anna) |
| Which patients benefit most? | **T-learner** and **X-learner** |
| How much do hospitals differ from each other? | **Mixed-effects model** |

**Results**

* **Golden solution:** passes all 14 tests. It estimates that the program saves **2.96 days** of antibiotics, close to the true value of **3.18**.
* **Four of six Gemini models** (**gemini-4-argon**, **gemini-4-hydrogen**, **gemini-4-neon** and **gemini-3.8-flash**) pass all 14 tests in every trial.
* **The other two** score lower on average: **gemini-4-carbon** 11.2 and **gemini-2.5-pro** 7.4 out of 14, mostly because some trials produced no usable results.
* **Prompt wording:** naming the main outcome in the prompt made no measurable difference for **gemini-2.5-pro**.
* **Main limit:** the tests are too easy to separate the four best models.

We built the benchmark around these key decisions:

* **Tests recompute the key numbers instead of trusting the model,** because a model can report a step as done while getting it wrong.
* **The headline estimate uses Callaway-Sant'Anna, not the common two-way fixed effects method,** because hospitals adopted the program in different years and the effect grows over time, which biases the simpler method (2.58 days against a true 3.18).
* **A model gets up to 5 attempts and sees its own errors,** because analysts also fix code after running it, and a single attempt would mostly measure first-draft mistakes.
* **Model-written code runs in a separate process with a time limit and without the API key,** so a crash or hang cannot stop the benchmark and the key is not exposed to code nobody has reviewed.
* **Every run is saved under a fixed model name, with no fallback to another model,** so anyone can see which model produced a score and check how.

---

## Table of contents

1. [Problem and significance](#problem-and-significance)
2. [Dataset and ground truth](#dataset-and-ground-truth)
3. [Methods and algorithms](#methods-and-algorithms)
4. [Golden solution results](#golden-solution-results)
5. [The 14 tests](#the-14-tests)
6. [Agent evaluation protocol](#agent-evaluation-protocol)
7. [Leaderboard](#leaderboard)
8. [Effect of stating the primary outcome](#effect-of-stating-the-primary-outcome)
9. [Testing and continuous integration](#testing-and-continuous-integration)
10. [Libraries and tools](#libraries-and-tools)
11. [Repository layout](#repository-layout)
12. [Quick start and reproduction](#quick-start-and-reproduction)
13. [Limitations](#limitations)
14. [Security notes](#security-notes)
15. [License](#license)

## Problem and significance

**Antimicrobial resistance** is classified by the World Health Organization as one of the ten greatest global public health threats. Stewardship programs respond to it by restricting broad-spectrum drugs and shortening treatment courses, which also reduces infections such as *Clostridioides difficile*. In real hospitals, those that adopt a program early can have better outcomes for other reasons, so a direct comparison mixes the effect of the program with the effect of the hospital. This mixing is called **confounding**.

A correct analysis needs four methods that depend on each other:

1. **Survival analysis**, because some patients have not yet improved when follow-up ends (**right-censored** patients) and cannot be treated as failures.
2. **Difference-in-differences**, because adoption is staggered across years and a before-and-after comparison against hospitals that never adopted is needed.
3. **Heterogeneous treatment effect estimation**, because the average effect can hide patient groups that benefit more.
4. **Mixed-effects modelling**, because patients in the same hospital are not independent of each other.

A task that needs all four, with one consistent primary outcome, tests whether a model can plan and carry out a multi-step analysis, not only run one method.

## Dataset and ground truth

`src/asp_benchmark/data_generation.py` creates `data/asp_study_data.csv` (11,830 patient admissions, 22 columns) and `data/ground_truth.json` from a fixed random seed (42), so the data can be regenerated exactly.

| Property | Value |
|---|---|
| Hospitals, regions, years | 15 hospitals in 5 regions, 2017 to 2022 |
| Adoption | 5 hospitals adopt in 2020, 4 adopt in 2021, 6 never adopt |
| Primary outcome | `antibiotic_duration`, in days |
| True average effect of ASP on treated admissions | -3.18 days |
| Effect over time | Depends on the adoption cohort and grows with time since adoption. For patients under 65, the 2020 cohort has effects of -2, -3 and -4 days in the adoption year and the two years after, and the 2021 cohort has -2.5 days in both of its post-adoption years |
| Effect by age | 1.32 times larger for patients aged 65 and over |
| Hospital variation | A hospital-level random intercept with a standard deviation of 1.8 days, so `antibiotic_duration` clusters strongly by hospital |
| A second outcome that does not cluster | `length_of_stay` has a measured intraclass correlation (ICC) of 0.037, against 0.231 for `antibiotic_duration`, because it depends mostly on the individual patient. It is included so that a model that picks the wrong outcome can be detected |
| Survival outcome | `time_to_improvement` is log-normal. ASP multiplies it by exp(-0.35), about 0.70 |
| Censoring | 29.5% of patients are censored, by a 28-day follow-up limit or by independent loss to follow-up. Censoring does not depend on calendar year. It is lower under ASP (79% of treated patients reach improvement against 68% of untreated), because treated patients improve sooner |

Columns: `patient_id`, `hospital_id`, `hospital_size`, `region`, `ward`, `year`, `age`, `sex`, `age_group`, `comorbidity_score`, `immune_compromised`, `infection_type`, `severity_score`, `asp_adoption_year` (9999 means never), `asp_active` (1 when the year is at or after the adoption year), `time_to_improvement`, `event_observed` (0 means censored), `antibiotic_duration`, `length_of_stay`, `readmission_30d`, `c_diff_infection`, `mortality`.

## Methods and algorithms

The golden solution (`src/asp_benchmark/golden.py`, also available as `notebooks/golden_notebook.ipynb`) applies the methods below to the four objectives. All objectives that need an outcome use `antibiotic_duration`.

### 1. Survival analysis

* **Kaplan-Meier estimator** (**lifelines**) of the probability that a patient has not yet improved, separately for patients under ASP and not under ASP. Censored patients stay in the risk set until their censoring time.
* **Cox proportional hazards model** (**lifelines**) of `time_to_improvement` with `asp_active` and patient covariates (age, severity, comorbidity score, immunocompromise, sex, infection type and ICU ward). The model is fitted by maximising the **partial likelihood**. The standard error uses the **robust sandwich variance** with observations grouped by `hospital_id`, so patients from the same hospital are not counted as independent.
* **Proportional hazards check**: a test on the scaled **Schoenfeld residuals** (`proportional_hazard_test` with the rank time transform), which gives one p-value per covariate.

### 2. Difference-in-differences

* A **hospital-year panel** of mean `antibiotic_duration` (15 hospitals times 6 years, 90 rows).
* **Two-way fixed effects** (**TWFE**) regression (**linearmodels** `PanelOLS`) with hospital and year effects and standard errors clustered by hospital. With staggered adoption and effects that change over time, TWFE compares already-treated hospitals with newly treated ones, so it can be biased. It is reported as a comparison.
* **Callaway-Sant'Anna estimator**, the headline estimate. For each adoption cohort *g* and year *t*, it computes the change in mean outcome of the cohort from the year before adoption (*g* minus 1) to *t*, minus the same change in never-adopting hospitals. These cohort-year effects are averaged with the number of treated patients as weights, by years since adoption (the event study) and over all post-adoption years (the overall ATT).
* **Hospital-cluster bootstrap**: 1,000 resamples of hospitals within each group give 95% confidence intervals.
* **Pre-trend test**: the event study includes the pre-adoption years (up to four years before adoption). The **parallel-trends** check is the average of all pre-adoption coefficients, with its bootstrap confidence interval and p-value.

### 3. Heterogeneous treatment effects

* **T-learner**: two outcome models, one fitted on treated patients and one on untreated patients. The individual effect is the difference between their predictions.
* **X-learner**: uses the two outcome models to impute individual effects for each group, fits models of those imputed effects, and combines them with weights from a **propensity model** (a classifier that predicts treatment), clipped to the range 0.05 to 0.95.
* Base models are **scikit-learn** `HistGradientBoostingRegressor` (150 iterations, depth 4, learning rate 0.06) and `HistGradientBoostingClassifier`. Covariates include patient characteristics, hospital indicators and year, because treatment varies by hospital and year.
* A **patient-level bootstrap** (30 resamples) gives a confidence interval for the difference in mean effect between patients aged 65 and over and patients under 40.

### 4. Mixed-effects modelling

* A **linear mixed model** (**statsmodels** `MixedLM`) of `antibiotic_duration` with a random intercept for each hospital, fitted by **restricted maximum likelihood** (**REML**).
* **Intraclass correlation** (**ICC**): ICC = hospital variance / (hospital variance + residual variance).
* **Model comparison**: **Akaike information criterion** (**AIC**) of the mixed model, fitted by maximum likelihood, against an ordinary least squares model with the same fixed effects.

## Golden solution results

| Quantity | Golden solution | Reference |
|---|---|---|
| Cox hazard ratio for ASP | 1.89 (robust SE 0.0202, unclustered SE 0.0243) | |
| TWFE estimate | -2.58 days | Biased |
| Callaway-Sant'Anna ATT | -2.96 days (95% CI -3.32 to -2.58) | True value -3.18 |
| Pre-trend (average of all leads) | -0.02 days (p = 0.83, 95% CI -0.18 to 0.16) | Smallest detectable effect about 0.25 days |
| X-learner mean effect on treated patients | -3.00 days | True value -3.18 |
| Age 65 and over minus under 40, effect difference (all patients) | -0.83 days (95% CI -1.25 to -0.36) | True difference -0.96 among treated patients |
| ICC of `antibiotic_duration` | 0.231 | |
| AIC, mixed model against OLS | 58,724 against 61,446 | Lower is better |

![Event study with true effects](docs/event_study.png)

The event study shows flat pre-adoption coefficients, which supports the parallel-trends assumption, and post-adoption estimates that follow the true effects, including their growth with time since adoption. TWFE averages that growth away and underestimates the effect:

![TWFE against Callaway-Sant'Anna against the truth](docs/att_comparison.png)

| Survival curves | Estimated effect by age group |
|---|---|
| ![Kaplan-Meier curves](docs/km_curves.png) | ![X-learner effect by age group](docs/cate_by_age.png) |

## The 14 tests

`src/asp_benchmark/scoring.py` scores a results file. Each test runs on its own, so one failure does not stop the others, and the score is the number of passed tests. Where possible, tests recompute reference values from `data/asp_study_data.csv` or compare against `data/ground_truth.json`. S3, S5, S6, S11 and S13 check only that the reported values have the right form and agree with each other. Three dataset checks (P1 to P3) are printed but not scored.

| ID | What is checked |
|---|---|
| S1 | The Cox hazard ratio is above 1 and within 15% of the recomputed value |
| S2 | The Cox standard error for ASP is between 0.5 and 2 times the recomputed hospital-clustered value |
| S3 | A dictionary of proportional-hazards p-values is reported. It includes `asp_active`, and every value is between 0 and 1 |
| S4 | The hospital-year panel has 90 unique rows and contains the true hospital-year means of `antibiotic_duration` |
| S5 | The event study has confidence intervals that contain the estimates and includes at least one pre-adoption coefficient |
| S6 | The pre-trend coefficient, p-value and confidence interval are consistent, and the data show no violation (p above 0.05, interval contains 0) |
| S7 | The TWFE estimate is within 0.3 days of the recomputed TWFE estimate |
| S8 | The staggered-adoption estimate is within 0.5 days of the true ATT |
| S9 | The individual-effect vector has one finite value per patient and a standard deviation above 0.3 |
| S10 | Patients aged 65 and over have a more negative mean effect than patients under 40, and the mean effect on treated patients is within 1.5 days of the truth |
| S11 | A confidence interval is reported for the difference in effect between older and younger patients |
| S12 | The reported ICC is within 50% of the ICC recomputed on `antibiotic_duration`. The message names the case where the value matches the `length_of_stay` ICC |
| S13 | The AIC of the mixed model is lower than the AIC of the model without random effects |
| S14 | The mixed-model ASP coefficient is within 1 day of the recomputed value and the random-effect variance is within 50% |

S2 checks that the reported standard error is plausible for a hospital-clustered Cox model. The exact value depends on the covariates, so S2 cannot prove that clustering was used. For that reason `evaluation/summarize_runs.py` also reports, without scoring it, whether the final generated script passes `cluster_col` to the Cox fit.

## Agent evaluation protocol

1. **Prompt.** `asp_benchmark.common.build_prompt` builds the prompt from the data: the dataset shape, column types, the first five rows and basic counts, the four objectives, the constraints, and the list of 17 required output variables with their meanings.
2. **Prompt conditions.** In the `original` condition, the mixed-model objective does not name the outcome. In the `pinned` condition, the prompt states that `antibiotic_duration` is the primary outcome for the difference-in-differences, treatment-effect and mixed-model objectives.
3. **Attempts.** The model writes **Python** code. The code runs in a separate process (`python -I`, 900-second limit). If it raises an error, the error text is sent back and the model writes corrected code. There are at most 5 attempts per trial.
4. **Model settings.** The model name is fixed, and there is no fallback to another model. The temperature is 0.7, and the random seed equals the trial number. Transient **API** errors are retried up to 5 times with increasing waiting time. These retries are not counted as attempts.
5. **Scoring.** The required outputs are saved as **JSON** and scored by `asp_benchmark.scoring`. A trial has *valid results* when the code ran and defined at least one required output. Trials without valid results score 0 and are included in all mean scores.
6. **Stored evidence.** For every trial, `results/runs/<model>/<prompt>/trial_<k>/` contains the prompt, each attempt's code and error output, the model name returned by the API, the results and the per-test scores.

## Leaderboard

Six Gemini models ran the `original` prompt. The leaderboard uses trials 0 to 4 of every model, a selection fixed in advance by trial number and not by score.

![Leaderboard of six Gemini models, 5 trials each](docs/leaderboard.png)

![Pass rate of each test for each model](docs/model_comparison_tests.png)

Observations:

* The four models with a mean of 14.0 need between 1.0 and 1.4 attempts on average.
* `gemini-4-carbon` scores 14 in four trials. In the fifth, the code ran but defined none of the required output variables, so the score is 0.
* `gemini-2.5-pro` needs 4.2 attempts on average. Two of its five trials never produced working code (errors such as misuse of the lifelines result objects, regression design matrices that are not full rank, event-time variable names in formulas, and an invalid `method` argument to `MixedLM.fit`). Its three valid trials average 12.3.
* Every leaderboard trial with valid results passes `cluster_col` to the Cox fit.
* Across all 45 stored trials, no reported ICC matched the ICC of `length_of_stay`. Every ICC test failure is a missing output.

In all 45 stored trials, the model name returned by the API (`model_reported` in `meta.json`) matches the name requested. The [Gemini models documentation](https://ai.google.dev/gemini-api/docs/models) describes the model families. The full table is in [results/comparison.md](results/comparison.md).

## Effect of stating the primary outcome

Because the `original` prompt does not name the outcome for the mixed model, a model could reasonably choose `length_of_stay`. To test whether naming it matters, `gemini-2.5-pro` was run 10 times with each prompt condition described in the [agent evaluation protocol](#agent-evaluation-protocol). This experiment is separate from the leaderboard and uses all 10 trials.

![gemini-2.5-pro scores per trial, original and pinned prompts](docs/agent_scores.png)

The pinned prompt scored 0.7 points higher on average, with a 95% bootstrap interval of -4.3 to +5.8, so the data cannot distinguish the two prompts. Trials with valid results score about the same (12.7 on average across 6 original trials and 11.9 across 7 pinned trials). In both prompts, every valid trial passed the ICC test, so the wording did not change which outcome was used.

![gemini-2.5-pro tests passed per trial](docs/test_matrix.png)

The S3 row (the proportional-hazards p-value dictionary) fails in 11 of the 13 trials with valid results, because the model did not return a dictionary that includes `asp_active`.

## Testing and continuous integration

The repository has two separate kinds of tests. The **14 scored tests** in `src/asp_benchmark/scoring.py` evaluate an analysis and are described in [The 14 tests](#the-14-tests). The **pytest tests** in `tests/` check that the benchmark itself works:

| File | What it checks |
|---|---|
| `tests/test_data.py` (3 tests) | The generator is deterministic for a fixed seed, the committed dataset matches it, and the design properties hold: 15 hospitals, 6 years, `asp_active` equal to year at or after adoption, and about 29.5% censoring |
| `tests/test_scoring.py` (5 tests) | The golden solution passes all 14 scored tests, a `length_of_stay` ICC is caught by the ICC test, a TWFE estimate reported as the staggered-adoption estimate is caught, missing outputs fail without stopping the other tests, and a proportional-hazards dictionary with only `asp_active` is accepted |
| `tests/test_agent.py` (7 tests) | Generated code runs in a separate process, errors and timeouts are returned as text, code fences are removed from model replies, the pinned prompt names the primary outcome while the original prompt does not, generated code does not receive the API key, and a failed client creation leaves no trial directory |

`pytest` runs the 15 tests in under 30 seconds. They need no API key and make no calls to the Gemini API.

**GitHub Actions** runs the same command on every push to `main` and on every pull request (`.github/workflows/ci.yml`). The workflow checks out the code, sets up Python 3.12 with a pip cache, installs `requirements.txt` and the package with `pip install -e .`, and runs `pytest -q`.

## Libraries and tools

| Purpose | Library or tool | Use in this project |
|---|---|---|
| Language | **Python** 3.12 | All code |
| Numerical computing | **NumPy**, **pandas**, **SciPy** | Seeded data generation and bootstraps, data handling, p-values and density curves |
| Statistical modelling | **lifelines** | Survival analysis |
| | **linearmodels** | Two-way fixed effects |
| | **statsmodels** | Mixed model and ordinary least squares |
| Machine learning | **scikit-learn** | Base models of the T- and X-learners |
| Visualisation | **matplotlib** | Figures |
| Language model access | **google-genai**, **python-dotenv** | Gemini API client and API key loading |
| Execution and storage | **subprocess** (Python standard library), **JSON** (data format) | Isolated code runs and result files without pickle |
| Notebooks | **Jupyter**, **jupytext**, **nbconvert**, **nbformat**, **ipykernel** | Notebooks built from the source scripts |
| Testing and automation | **pytest**, **GitHub Actions** | Tests and continuous integration |
| Packaging | **setuptools** with `pyproject.toml` | Installable `asp_benchmark` package |

## Repository layout

```
antimicrobial-stewardship-causal-inference-llm-agent-benchmark/
├── src/asp_benchmark/
│   ├── data_generation.py       # synthetic data generator, writes data/
│   ├── golden.py                # expert solution, source of the golden notebook
│   ├── scoring.py               # the 14 scored tests
│   ├── agent.py                 # Gemini agent: prompting, isolated code execution, scoring of one trial
│   ├── common.py                # required outputs, prompt builder, JSON read and write
│   ├── stats.py                 # bootstrap intervals
│   └── paths.py                 # repository paths
├── evaluation/
│   ├── run_agent.py             # command line to run agent trials
│   ├── list_models.py           # lists the Gemini models available to your API key
│   ├── rescore_runs.py          # re-scores stored trials without calling the API
│   └── summarize_runs.py        # writes results/summary.json and results/comparison.md
├── scripts/
│   ├── make_figures.py          # writes the figures in docs/
│   ├── make_badges.py           # writes the badges in docs/images/badges/
│   └── build_notebooks.py       # regenerates the three notebooks
├── data/
│   ├── asp_study_data.csv       # 11,830 admissions x 22 columns
│   └── ground_truth.json        # true effects used to check estimates
├── notebooks/
│   ├── golden_notebook.ipynb    # golden solution with stored outputs
│   ├── unit_test_notebook.ipynb # scores a results file, with stored outputs
│   └── agent_notebook.ipynb     # runs one agent trial
├── results/
│   ├── golden_results.json      # outputs of the golden solution
│   ├── golden_extras.json       # interval of the headline estimate, used by a figure
│   ├── summary.json             # leaderboard and prompt-experiment statistics
│   ├── comparison.md            # leaderboard and prompt-experiment tables
│   └── runs/                    # prompts, code, errors and scores for every trial
├── tests/                       # pytest tests for the generator, the scoring and the code runner
├── docs/                        # figures and badges used in this README
├── .github/workflows/ci.yml     # GitHub Actions: runs pytest on every push and pull request
├── pyproject.toml               # package definition and pytest settings
├── requirements.txt             # pinned dependencies
├── .env.example                 # template for GEMINI_API_KEY
├── SECURITY.md
└── LICENSE
```

## Quick start and reproduction

```bash
git clone https://github.com/anandapurva55/antimicrobial-stewardship-causal-inference-llm-agent-benchmark
cd antimicrobial-stewardship-causal-inference-llm-agent-benchmark
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# Tests
.venv/bin/pytest

# Golden solution and its score (the dataset is already in data/)
.venv/bin/python -m asp_benchmark.golden
.venv/bin/python -m asp_benchmark.scoring results/golden_results.json

# Optional: regenerate the dataset
.venv/bin/python -m asp_benchmark.data_generation

# Agent trials: copy .env.example to .env and set GEMINI_API_KEY first.
# Finished trials are skipped, so a command can be repeated.
.venv/bin/python evaluation/list_models.py
.venv/bin/python evaluation/run_agent.py --model gemini-4-argon --condition original --trials 5
.venv/bin/python evaluation/run_agent.py --model gemini-2.5-pro --condition pinned --trials 10

# Summaries, figures and notebooks
.venv/bin/python evaluation/rescore_runs.py     # optional: re-score stored trials after changing the tests
.venv/bin/python evaluation/summarize_runs.py
.venv/bin/python scripts/make_figures.py
.venv/bin/python scripts/build_notebooks.py
```

`evaluation/run_agent.py` options: `--model` (any Gemini model name available to your key), `--condition` (`original` or `pinned`), `--trials`, `--start` (first trial number), `--temperature` (default 0.7), `--max-attempts` (default 5) and `--exec-timeout` (seconds, default 900).

## Limitations

* The leaderboard has 5 trials per model. A model that is perfect in all 5 could still fail in up to about half of all runs (95% confidence), so a tie does not show that two models are equal.
* The tests have a ceiling. Four models reach 14 out of 14, so harder objectives would be needed to rank them.
* Two tests were loosened after the first runs because they were stricter than the prompt. S2 originally required the Cox standard error to match one covariate set within 15%, and S3 originally required at least 5 covariates, which the prompt does not state. The stored trials were rescored with the final tests. The S3 change moves `gemini-3.8-flash` from 13 to 14 and therefore changes the ranking.
* The golden solution, `data/ground_truth.json` and the prompts are public, so a future model could have seen them. `python -m asp_benchmark.data_generation --seed 7`, with the environment variables `ASP_DATA_DIR` and `ASP_RESULTS_DIR` set to other folders, creates a fresh dataset without touching the committed files. The golden solution scores 14 out of 14 on seeds 7 and 2026. The Gemini trials used the committed seed (42) only.
* Hospital effects in the synthetic data are drawn independently of adoption timing, so the benchmark does not test whether a model can handle hospitals that select into the program.
* The survival times are log-normal, so the proportional hazards assumption of the Cox model does not hold exactly, and the golden solution's test rejects it for `asp_active`. The hazard ratio of 1.89 is an average over the follow-up period.
* The data have two adoption cohorts, so effect differences that depend on more cohorts cannot be tested.
* The four `gemini-4-*` names are model identifiers returned by the API, which gives no description of how they differ.
* All data are synthetic. Results do not measure performance on real clinical data, which has missing values, measurement error and unknown confounding.
* Model outputs vary between runs. The API does not guarantee identical output for the same seed.

## Security notes

* Model-written code runs in a separate process with a time limit and a minimal environment that does not include `GEMINI_API_KEY`. This is not a sandbox: the process can still read any file the user can read, including `.env`, and can use the network. Use a container or virtual machine for models that are not trusted.
* To report a vulnerability, follow [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
