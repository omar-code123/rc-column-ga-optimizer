# RC Column Cost Optimization (ACI 318-19) using Genetic Algorithms

A prototype demonstrating structural cost optimization by coupling
a genetic algorithm (DEAP) with the ACI 318-19 axial capacity check
for a reinforced concrete tied column.

## Problem

Given a factored axial load demand `Pu`, find the column cross-section
size `b` (mm, square section) and longitudinal reinforcement ratio
`rho` that **minimize material cost** (concrete + steel per meter of
column length) while satisfying:

```
phi * Pn_max >= Pu
```

where `Pn_max` is computed per **ACI 318-19 Section 22.4** for a
tied column under pure axial load:

```
Pn = 0.85 * f'c * (Ag - Ast) + fy * Ast
phi * Pn_max = 0.80 * phi * Pn      (phi = 0.65 for tied columns)
```

## Method

- **Design variables:** section size `b` (250–700 mm), reinforcement
  ratio `rho` (1%–8%, per ACI limits)
- **Objective:** minimize concrete + steel cost per meter of column
- **Constraint handling:** penalty method — infeasible designs
  (capacity < demand) receive a large cost penalty, guiding the
  population toward the feasible region
- **GA operators:** blend crossover (`cxBlend`), Gaussian mutation
  (`mutGaussian`), tournament selection

## Baseline comparison

The script also generates a simple manual/trial-and-error design
(fixed 2% reinforcement, section size increased in 50 mm steps until
capacity is met) to quantify the GA's cost savings against a typical
first-pass manual design.

## Usage

```bash
pip install deap matplotlib numpy
python optimize_column.py
```

Edit the design inputs (`Pu`, `fc`, `fy`, unit costs) at the top of
the script to match your case study.

## Output

- Console log of GA convergence per generation
- Optimal column size, reinforcement ratio, and material cost
- Baseline manual design for comparison
- `convergence_plot.png` — best cost vs. generation

## Example result

| | Column size | Reinforcement | phi*Pn_max | Cost/m |
|---|---|---|---|---|
| GA-optimized | 442.6 x 442.6 mm | 1.00% | 3000.0 kN | 137.10 |
| Manual baseline | 450.0 x 450.0 mm | 2.00% | 3516.0 kN | 212.52 |

**~35% cost reduction** vs. the manual baseline, with the optimized
design sitting exactly at the capacity limit (no wasted material
margin) — a reminder that GA-optimal solutions are mathematically
tight and should be reviewed against practical safety margins and
commercially available rebar/formwork sizes before real-world use.

## Next steps

- Extend to combined axial + bending (P-M interaction) for more
  realistic loading
- Add discrete rebar selection (standard bar sizes/counts) instead
  of continuous reinforcement ratio
- Apply to a multi-story column stack with varying axial demand per
  floor (high-rise case study)

## Author

Omar — Civil Engineering student, developed as a prototype for
KAUST VSRP research interest in computational structural mechanics.
