import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from molevogen.deepmolgen import smUtils
from molevogen.molevo.optimization.problem import chemicalReporter
from molevogen.molevo.utils.utilities import ls_mixer
from molevogen.molevo.utils.loadModels import loadGenerativeModels, get_config_from_json
from molevogen.molevo.optimization import set_default_engine, get_default_engine
from molevogen.molevo.optimization import EA

import torch
import numpy as np
import itertools
import os

import random

import warnings
from datetime import datetime
from typing import Any, cast

warnings.filterwarnings("ignore")


def initialize_population(configs):
    model = loadGenerativeModels(configs)
    model.batchSize = 512
    model.modelEncoder.batchSize = model.batchSize
    model.modelDecoder.batchSize = model.batchSize

    # Default to "percentage"
    init_pop_type = configs.get("init_pop_type", "percentage").lower()
    if init_pop_type == "percentage":
        indivList, num_random = initializeIndivListPercentage(configs, model)
    elif init_pop_type == "fill":
        indivList, num_random = initializeIndivListFill(configs, model)
    elif init_pop_type == "clustered":
        indivList, num_random = initializeIndivListClustered(configs, model)
    elif init_pop_type == "random":
        indivList, num_random = initializeIndivListRandom(configs, model)
    else:
        raise ValueError(
            f"Unknown init_pop_type '{init_pop_type}'. Valid options are 'percentage', 'fill', 'clustered', or 'random'."
        )

    # Generate latent vectors from the indivList and fill with random vectors if needed
    init_pop = generateLatentVectors(indivList, model)
    if num_random > 0:
        random_latents = torch.randn(num_random, model.modelEncoder.latentSize).tolist()
        init_pop += random_latents

    return init_pop, model


# Function to generate latent vectors from a given list of individuals
def generateLatentVectors(indivList, model):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    init_pop = []
    for b in range(0, len(indivList), model.batchSize):
        batch = indivList[b : b + model.batchSize]
        init = model.mols2latent(model.inputPrep(batch).to(device)).detach().cpu().numpy()
        init_pop += [c.tolist() for c in init]
    return init_pop


# Percentage-based initialization
def initializeIndivListPercentage(configs, model):
    # Default to 50% if not specified
    percentage = configs.get("percentage", 50)
    # Ensure percentage is between 0 and 100
    percentage = max(0, min(100, percentage))

    indivList = smUtils.readSmilesFile(configs["basePath"] + configs["init_pop_path"])
    num_default = int(configs["init_pop_size"] * (percentage / 100))
    num_random = int(configs["init_pop_size"]) - num_default

    if len(indivList) > num_default:
        indivList = random.sample(indivList, num_default)

    indivList = model.notation.fromSMILES(indivList)
    return indivList, num_random


# Fill initialization
def initializeIndivListFill(configs, model):
    indivList = smUtils.readSmilesFile(configs["basePath"] + configs["init_pop_path"])
    indivList = model.notation.fromSMILES(indivList)

    num_random = max(0, int(configs["init_pop_size"]) - len(indivList))
    return indivList, num_random


# Clustered initialization
def initializeIndivListClustered(configs, model):
    smiles_dict, list_of_smiles = smUtils.readSmilesFileClustered(
        configs["basePath"] + configs["init_pop_path"]
    )
    indivList = []

    num_default = min(int(configs["init_pop_size"]), len(list_of_smiles))
    num_random = max(0, int(configs["init_pop_size"]) - num_default)

    clusters = list(smiles_dict.keys())
    clusters_cycle = itertools.cycle(clusters)
    for _ in range(num_default):
        cluster_id = next(clusters_cycle)
        smile_selected = random.sample(smiles_dict[cluster_id], 1)[0]
        indivList.append(smile_selected)

    indivList = model.notation.fromSMILES(indivList)
    return indivList, num_random


# Random-only initialization
def initializeIndivListRandom(configs, model):
    # No molecules are used; all population members are random vectors
    indivList = []
    # Entire population size is random
    num_random = int(configs["init_pop_size"])
    return indivList, num_random


def perturbPop(init_pop, size=100, ratios=5):
    return ls_mixer(init_pop, size, ratios)


def savePop(
    final_pop,
    configs,
    objectiveFuncNames,
    objectiveFunctions,
    totalGenerations,
    complete_pop_flag=False,
    population_metadata=None,
):
    """
    Optimized savePop function that uses already computed scores instead of recalculating.
    Decodes latent vectors to SMILES only once for efficiency.
    """

    # Load model only for decoding (no re-evaluation needed!)
    model = loadGenerativeModels(configs)
    model.batchSize = (
        len(final_pop) if len(final_pop) < configs["init_pop_size"] else configs["init_pop_size"]
    )
    model.modelDecoder.batchSize = model.batchSize

    _m = configs["model"]
    _mname = (_m[0] if isinstance(_m, list) else str(_m)).replace("_prior", "")
    if complete_pop_flag:
        destFile = configs["resultsPath"] + "{:s}_COMPLETE_{:s}.csv".format(_mname, configs["time"])
    else:
        destFile = configs["resultsPath"] + "{:s}_FINAL_{:s}.csv".format(_mname, configs["time"])

    # SO with AggregatedSum: one optimized objective plus per-component scores; keep both in the CSV
    _first = final_pop[0] if len(final_pop) else None
    _first_attrs = getattr(_first, "attributes", None) or {}
    _first_objs = getattr(_first, "objectives", None)
    if _first_objs is None:
        _first_objs = getattr(_first, "fitness", None) or []
    so_aggregate = (
        _first is not None
        and len(_first_objs) == 1
        and len(_first_attrs.get("component_scores", [])) == len(objectiveFuncNames.split(";"))
    )
    header_names = objectiveFuncNames + (";weighted_score" if so_aggregate else "")

    with open(destFile, "w") as f:
        # Write header
        if complete_pop_flag:
            f.write("SMILES;Generation;Evaluations;" + header_names + "\n")
        else:
            f.write("SMILES;" + header_names + "\n")

        # Decode all latent vectors to SMILES in one batch (efficient!)
        listLatents = [
            getattr(solut, "variables", getattr(solut, "values", solut)) for solut in final_pop
        ]
        temperature = configs.get("temperature", 0.5)
        listSMILES = model.latent2smiles(np.array(listLatents), temperature=temperature)

        # Check if we have stored objectives or need to evaluate
        has_stored_objectives = all(
            (hasattr(sol, "objectives") and sol.objectives is not None)
            or (hasattr(sol, "fitness") and sol.fitness is not None)
            for sol in final_pop
        )

        listScores = None
        if not has_stored_objectives and objectiveFunctions:
            # No stored objectives - this happens in directSample case or other non-EA scenarios
            # Fall back to evaluation (needed for directSample compatibility)
            print("No stored objectives found - evaluating molecules (directSample mode)")
            fn_problem = chemicalReporter(objectiveFunctions, configs=configs)
            listScores, _ = fn_problem.evaluate_solution(listLatents)
            use_evaluation = True
        else:
            # Has stored objectives - use them (EA evolution case)
            print("Using stored objectives from evolution (no re-evaluation needed)")
            use_evaluation = False

        pop = []
        skipped_count = 0
        n_expected_cols = len(objectiveFuncNames.split(";"))

        for i, solution in enumerate(final_pop):
            if use_evaluation and listScores is not None:
                # Use freshly computed scores (directSample case)
                stored_objectives = listScores[i]
            else:
                # Use ALREADY COMPUTED scores from evolution (EA case)
                if hasattr(solution, "objectives") and solution.objectives is not None:
                    stored_objectives = solution.objectives
                elif hasattr(solution, "fitness") and solution.fitness is not None:
                    stored_objectives = solution.fitness
                else:
                    smiles_info = listSMILES[i] if i < len(listSMILES) else "N/A"
                    print(
                        f"Warning: No stored objectives found for solution {i} (SMILES: {smiles_info}), skipping..."
                    )
                    skipped_count += 1
                    continue

            pop.append(listSMILES[i])

            # Check for component scores (SO mode with AggregatedSum)
            solution_attrs = getattr(solution, "attributes", {}) or {}
            component_scores = solution_attrs.get("component_scores", None)

            if component_scores is not None and len(component_scores) == n_expected_cols:
                # Use individual component scores for CSV columns
                a = [str(float(s)) for s in component_scores]
                if so_aggregate:
                    a.append(str(float(stored_objectives[0])))
            else:
                # Convert objectives to strings, reversing JMetal's internal negation
                # JMetal negates maximization objectives (stores as -score); reverse that for output
                a = []
                for j, score in enumerate(stored_objectives):
                    val = float(score)
                    if (
                        objectiveFunctions
                        and j < len(objectiveFunctions)
                        and getattr(objectiveFunctions[j], "maximize", False)
                    ):
                        val = abs(val)  # Reverse JMetal negation for maximization objectives
                    a.append(str(val))

            # Write to file with generation info if needed
            if complete_pop_flag:
                # Try to get metadata from PopulationObserver first (more reliable)
                generation = -1
                evaluations = -1

                if population_metadata and i < len(population_metadata):
                    # Use separate metadata from PopulationObserver
                    generation, evaluations = population_metadata[i]
                else:
                    # Fall back to solution attributes
                    solution_attrs = getattr(solution, "attributes", {})
                    generation = solution_attrs.get("generation", -1)
                    evaluations = solution_attrs.get("evaluations", -1)

                f.write(f"{listSMILES[i]};{generation};{evaluations};{';'.join(a)}\n")
            else:
                f.write(str(listSMILES[i]) + ";" + ";".join(a) + "\n")

    # Record generation count
    with open(configs["resultsPath"] + "generations.txt", "a") as f:
        f.write(str(totalGenerations) + ";" + configs["time"] + "\n")

    if skipped_count > 0:
        print(f"Skipped {skipped_count} molecules due to missing objectives")
    print(f"Saved {len(pop)} molecules to {destFile} using stored scores (no re-evaluation)")
    return destFile


def run_EA_pipeline(configs, objective):

    # set_default_engine('inspyred')
    set_default_engine("jmetal")

    # Read configurations
    generations = configs["generations"]
    algorithm = configs["algorithm"]

    # normalize model & time in configs
    if "model" in configs and isinstance(configs["model"], (list, tuple)):
        configs["model"] = configs["model"][0]
    configs.setdefault("time", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    configs.setdefault("resultsPath", "results/")
    os.makedirs(configs["resultsPath"], exist_ok=True)

    # Initialize Population (returns initial population and trained model)
    init_pop, trained_gen_model = initialize_population(configs)

    # Initialize Objectives
    problem, objectiveFuncNames, objectiveFunctions = objective(configs)

    # Inject the already-loaded generative model so the problem doesn't reload it
    if hasattr(problem, "gen_model"):
        problem.gen_model = trained_gen_model

    # Initialize EA - pass model through factory
    ea = EA(
        problem,
        initial_population=init_pop,
        max_generations=generations,
        mp=False,
        visualizer=False,
        algorithm=algorithm,
        batched=True,
        configs=configs,
        model=trained_gen_model,
    )

    # Run EA - accept multiple return formats from different engine wrappers
    result = cast(Any, ea.run())

    final_pop = None
    population_complete = None
    stats = None
    population_metadata = None

    if isinstance(result, tuple):
        if len(result) == 4:
            final_pop, population_complete, stats, population_metadata = result
        elif len(result) == 3:
            final_pop, population_complete, stats = result
        elif len(result) == 2:
            final_pop, second = result
            if isinstance(second, dict):
                stats = second
            else:
                population_complete = second
        else:
            # unexpected tuple shape, try best-effort
            final_pop = result[0]
    else:
        final_pop = result

    # Generations calculation (safe fallback)
    try:
        ea_any = cast(Any, ea)
        if get_default_engine() == "jmetal":
            totalGenerations = int(
                ea_any.termination_criterion.evaluations / ea_any.population_size
            )
        else:
            totalGenerations = ea.max_generations
    except Exception:
        totalGenerations = configs.get("generations", getattr(ea, "max_generations", None))

    # Save final population
    destFile = savePop(final_pop, configs, objectiveFuncNames, objectiveFunctions, totalGenerations)

    # Save complete population and stats if present
    if population_complete is not None:
        savePop(
            population_complete,
            configs,
            objectiveFuncNames,
            objectiveFunctions,
            totalGenerations,
            complete_pop_flag=True,
            population_metadata=population_metadata,
        )

        # write stats only if present
        if stats:
            _model = configs.get("model", "")
            model_name = (_model[0] if isinstance(_model, list) else str(_model)).replace(
                "_prior", ""
            )
            time_tag = configs.get("time")
            stats_path = os.path.join(configs["resultsPath"], f"{model_name}_{time_tag}__stats.pkl")
            with open(stats_path, "wb") as f:
                pickle.dump(stats, f)

        # Save evolution timeline and failure data for publication analysis
        # This critical data can only be captured during evolution
        ea_any = cast(Any, ea)
        if hasattr(ea_any, "population_observer"):
            observer = ea_any.population_observer
            evolution_data = {
                "timeline": getattr(observer, "evolution_timeline", []),
                "evaluation_failures": getattr(observer, "evaluation_failures", {}),
                "generation_metadata": getattr(observer, "generation_metadata", []),
                "pareto_front_history": getattr(observer, "pareto_front_history", []),
                "molecular_diversity_history": getattr(observer, "molecular_diversity_history", []),
                "config_snapshot": {
                    "population_size": configs.get("init_pop_size", 20),
                    "generations": configs.get("generations", 3),
                    "algorithm": configs.get("algorithm", "NSGAIII"),
                    "model": configs.get("model", "unknown"),
                    "seed": configs.get("run_seed"),
                },
            }

            _model = configs.get("model", "")
            model_name = (_model[0] if isinstance(_model, list) else str(_model)).replace(
                "_prior", ""
            )
            time_tag = configs.get("time")
            evolution_path = os.path.join(
                configs["resultsPath"], f"{model_name}_{time_tag}__evolution_data.pkl"
            )
            with open(evolution_path, "wb") as f:
                pickle.dump(evolution_data, f)
            print(f"Saved evolution timeline and failure data to {evolution_path}")

    # Generate HTML report (opt-out via generate_report: false in config)
    if configs.get("generate_report", True):
        try:
            generate_ea_report(configs)
        except Exception as e:
            print(f"Warning: report generation failed: {e}")

    return destFile


def generate_ea_report(configs):
    """Generate an HTML report from the EA results directory.

    Copies EA_Report_Template.ipynb into the results folder, executes it
    via nbconvert, and produces an HTML report — same pattern as
    deepmolgen's executeNotebook().

    Parameters
    ----------
    configs : dict
        Must contain 'resultsPath'. Optionally 'model' and 'time' for naming.
    """
    results_dir = Path(configs["resultsPath"]).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    # Locate template
    template_dir = Path(__file__).resolve().parent / "templates"
    template_file = template_dir / "EA_Report_Template.ipynb"
    if not template_file.exists():
        print(f"Report template not found at {template_file}")
        return None

    # Copy template into results dir
    cp_file = results_dir / template_file.name
    shutil.copy2(template_file, cp_file)

    _model = configs.get("model", "EA")
    model_name = (_model[0] if isinstance(_model, list) else str(_model)).replace("_prior", "")
    time_tag = configs.get("time", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    out_stem = f"report_{model_name}_{time_tag}"

    cmd = [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "html",
        "--execute",
        "--ExecutePreprocessor.timeout=600",
        "--output",
        out_stem,
        "--output-dir",
        str(results_dir),
        str(cp_file),
    ]

    # Set results dir as env var for the notebook to pick up
    env = os.environ.copy()
    env["EA_RESULTS_DIR"] = str(results_dir)

    print("Generating EA report...")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Report generation failed:\n{result.stderr[-2000:]}")
    else:
        report_path = results_dir / f"{out_stem}.html"
        print(f"Report saved to {report_path}")

    # Clean up copied template
    try:
        cp_file.unlink()
    except FileNotFoundError:
        pass

    return str(results_dir / f"{out_stem}.html")


if __name__ == "__main__" and True:
    from molevogen.molevo import caseStudies

    # Set seeds
    seed = 41
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import tensorflow as tf

    try:
        tf.random.set_seed(seed)
    except AttributeError:
        tf.compat.v1.set_random_seed(seed)

    configPath = (
        "/home/malves/phd/code/sweetea/sweetea/configs/tartarus/SMILES_VAE_configs_test.json"
    )

    configs = get_config_from_json(configPath)
    if configs is None:
        raise ValueError(f"Failed to load config from {configPath}")

    # Extract first element from list-type config values
    for key in ["model", "modelPath", "modelConfigs"]:
        value = configs.get(key)
        if value is not None and isinstance(value, list):
            configs[key] = value[0]

    # Get case name and instantiate case study
    case_name = configs.get("case")
    if case_name is None:
        raise ValueError("'case' not found in config file")
    case_name = case_name[0] if isinstance(case_name, list) else case_name

    case = getattr(caseStudies, case_name)(configs)
    objective = case.objective

    run_EA_pipeline(configs, objective)
