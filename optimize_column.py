"""
RC Column Cost Optimization using Genetic Algorithm (ACI 318-19)
==================================================================
Optimizes a single square tied reinforced concrete column cross-section
to minimize material cost while satisfying the ACI 318-19 axial
capacity requirement (Section 22.4 - Tied Column, pure axial case).

Design variables:
    b, h  : cross-section width and depth (mm), assumed square (b = h)
    rho   : longitudinal reinforcement ratio (Ast / Ag)

Objective:
    Minimize total material cost per meter of column length
    (concrete cost + steel cost)

Constraint:
    phi * Pn_max >= Pu   (factored axial capacity must exceed factored load)

Author: Omar (with Claude) - VSRP prototype demo
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# ------------------------------------------------------------------
# 1. DESIGN INPUTS (edit these to match your case study)
# ------------------------------------------------------------------
Pu = 3000.0          # kN, factored axial load demand
fc = 30.0             # MPa, concrete compressive strength (f'c)
fy = 420.0            # MPa, steel yield strength
phi = 0.65            # strength reduction factor, tied columns (ACI 318-19 Table 21.2.2)
tied_factor = 0.80    # max axial strength factor for tied columns (ACI 22.4.2.1)

cost_concrete = 350.0  # cost per m3 of concrete (currency units)
cost_steel = 4.5        # cost per kg of steel (currency units)
steel_density = 7850.0  # kg/m3

# Variable bounds
b_min, b_max = 250.0, 700.0     # mm, section dimension (square column)
rho_min, rho_max = 0.01, 0.08   # ACI 318-19 limits: 1% to 8%

# ------------------------------------------------------------------
# 2. ACI 318-19 AXIAL CAPACITY CHECK (tied column, pure axial case)
# ------------------------------------------------------------------
def axial_capacity(b, rho):
    """Returns phi*Pn_max in kN for a square column of side b (mm)
    with reinforcement ratio rho."""
    Ag = b * b                       # gross area, mm^2
    Ast = rho * Ag                   # steel area, mm^2
    Pn = 0.85 * fc * (Ag - Ast) + fy * Ast   # N  (fc, fy in MPa = N/mm^2)
    phi_Pn_max = tied_factor * phi * Pn      # N
    return phi_Pn_max / 1000.0       # convert to kN


def material_cost(b, rho):
    """Returns material cost per meter of column length."""
    Ag_m2 = (b / 1000.0) ** 2                     # m^2
    Ast_m2 = rho * Ag_m2                            # m^2
    concrete_vol = (Ag_m2 - Ast_m2) * 1.0           # m^3 per 1 m length
    steel_vol = Ast_m2 * 1.0                        # m^3 per 1 m length
    steel_weight = steel_vol * steel_density         # kg per 1 m length

    cost = concrete_vol * cost_concrete + steel_weight * cost_steel
    return cost


# ------------------------------------------------------------------
# 3. GENETIC ALGORITHM SETUP (DEAP)
# ------------------------------------------------------------------
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("attr_b", random.uniform, b_min, b_max)
toolbox.register("attr_rho", random.uniform, rho_min, rho_max)
toolbox.register("individual", tools.initCycle, creator.Individual,
                  (toolbox.attr_b, toolbox.attr_rho), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)


def evaluate(individual):
    b, rho = individual
    b = np.clip(b, b_min, b_max)
    rho = np.clip(rho, rho_min, rho_max)

    cost = material_cost(b, rho)
    capacity = axial_capacity(b, rho)

    # Penalty if capacity is insufficient (soft constraint)
    if capacity < Pu:
        deficit_ratio = (Pu - capacity) / Pu
        penalty = 1e5 * (1 + deficit_ratio) ** 2
        cost += penalty

    return (cost,)


toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=[20, 0.01], indpb=0.3)
toolbox.register("select", tools.selTournament, tournsize=3)


def repair(individual):
    """Keep genes within valid bounds after crossover/mutation."""
    individual[0] = float(np.clip(individual[0], b_min, b_max))
    individual[1] = float(np.clip(individual[1], rho_min, rho_max))
    return individual


# ------------------------------------------------------------------
# 4. RUN THE GA
# ------------------------------------------------------------------
def main():
    random.seed(42)
    pop_size = 80
    n_gen = 60

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    best_per_gen = []

    for gen in range(n_gen):
        offspring = algorithms.varAnd(pop, toolbox, cxpb=0.6, mutpb=0.3)
        for ind in offspring:
            repair(ind)
        fits = list(map(toolbox.evaluate, offspring))
        for ind, fit in zip(offspring, fits):
            ind.fitness.values = fit
        pop = toolbox.select(offspring, k=len(pop))
        hof.update(pop)
        record = stats.compile(pop)
        best_per_gen.append(record["min"])
        print(f"Gen {gen+1:3d} | best cost so far: {hof[0].fitness.values[0]:10.2f}")

    best = hof[0]
    b_opt, rho_opt = best[0], best[1]
    cap_opt = axial_capacity(b_opt, rho_opt)
    cost_opt = material_cost(b_opt, rho_opt)

    print("\n" + "=" * 55)
    print("OPTIMIZATION RESULT")
    print("=" * 55)
    print(f"Column size (b x h)     : {b_opt:.1f} x {b_opt:.1f} mm")
    print(f"Reinforcement ratio rho : {rho_opt*100:.2f} %")
    print(f"phi*Pn_max              : {cap_opt:.1f} kN  (demand Pu = {Pu:.1f} kN)")
    print(f"Material cost / m       : {cost_opt:.2f} currency units")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 5. BASELINE COMPARISON (simple manual/trial design)
    # ------------------------------------------------------------------
    # A typical manual first guess: round up section size in 50mm steps,
    # fixed rho = 0.02 (2%), increasing b until capacity is satisfied.
    b_manual = b_min
    rho_manual = 0.02
    while axial_capacity(b_manual, rho_manual) < Pu and b_manual < b_max:
        b_manual += 50.0
    cost_manual = material_cost(b_manual, rho_manual)
    cap_manual = axial_capacity(b_manual, rho_manual)

    print("\nBASELINE (manual trial-and-error design)")
    print(f"Column size (b x h)     : {b_manual:.1f} x {b_manual:.1f} mm")
    print(f"Reinforcement ratio rho : {rho_manual*100:.2f} %")
    print(f"phi*Pn_max              : {cap_manual:.1f} kN")
    print(f"Material cost / m       : {cost_manual:.2f} currency units")

    savings = (1 - cost_opt / cost_manual) * 100
    print(f"\nGA cost savings vs manual baseline: {savings:.1f}%")

    # ------------------------------------------------------------------
    # 6. CONVERGENCE PLOT
    # ------------------------------------------------------------------
    plt.figure(figsize=(7, 4.5))
    plt.plot(best_per_gen, linewidth=2)
    plt.xlabel("Generation")
    plt.ylabel("Best cost (currency units / m)")
    plt.title("GA Convergence — RC Column Cost Optimization (ACI 318-19)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/convergence_plot.png", dpi=150)
    print("\nConvergence plot saved to convergence_plot.png")


if __name__ == "__main__":
    main()
