"""
Synthetic ILP instance generators.

All generators produce binary ILPs (x in {0,1}^n) since these are
the most natural testbed for LP relaxation tightening techniques.
"""

from __future__ import annotations
import numpy as np
from .ilp_instance import ILPInstance


def generate_random_binary_ilp(
    n_vars: int = 20,
    n_constrs: int = 10,
    density: float = 0.4,
    coef_range: tuple = (1, 10),
    rhs_frac: float = 0.5,
    seed: int | None = None,
) -> ILPInstance:
    """
    Random binary ILP:  min  c^T x
                        s.t. A x <= b
                             x in {0,1}^n

    RHS set to rhs_frac * sum of row coefficients so constraints are
    non-trivially binding.
    """
    rng = np.random.default_rng(seed)

    # Objective: random positive or negative coefficients
    c = rng.integers(coef_range[0], coef_range[1] + 1, size=n_vars).astype(float)
    c *= rng.choice([-1, 1], size=n_vars)

    # Constraint matrix: sparse with given density
    mask = rng.random((n_constrs, n_vars)) < density
    A = rng.integers(coef_range[0], coef_range[1] + 1, size=(n_constrs, n_vars)).astype(float)
    A *= mask

    # RHS: fraction of row sum (ensures feasibility with x=0 and some slack)
    row_sums = A.sum(axis=1)
    b = np.ceil(rhs_frac * row_sums)
    b = np.maximum(b, 1.0)  # ensure non-negative RHS

    int_vars = set(range(n_vars))
    return ILPInstance(
        c=c, A_ub=A, b_ub=b,
        lb=np.zeros(n_vars), ub=np.ones(n_vars),
        int_vars=int_vars,
        name=f"random_{n_vars}x{n_constrs}",
    )


def generate_knapsack(
    n_items: int = 20,
    capacity_frac: float = 0.5,
    seed: int | None = None,
) -> ILPInstance:
    """
    0/1 Knapsack:  max  profit^T x  (rewritten as min -profit^T x)
                   s.t. weight^T x <= capacity
                        x in {0,1}^n
    """
    rng = np.random.default_rng(seed)
    profit = rng.integers(1, 20, size=n_items).astype(float)
    weight = rng.integers(1, 10, size=n_items).astype(float)
    capacity = capacity_frac * weight.sum()

    c = -profit  # minimization
    A = weight[None, :]
    b = np.array([capacity])

    int_vars = set(range(n_items))
    return ILPInstance(
        c=c, A_ub=A, b_ub=b,
        lb=np.zeros(n_items), ub=np.ones(n_items),
        int_vars=int_vars,
        name=f"knapsack_{n_items}",
    )


def generate_set_cover(
    n_elements: int = 15,
    n_sets: int = 20,
    density: float = 0.3,
    seed: int | None = None,
) -> ILPInstance:
    """
    Weighted Set Cover:  min  cost^T x
                         s.t. A x >= 1  (each element covered)
                              x in {0,1}^n

    Rewritten as: -A x <= -1
    """
    rng = np.random.default_rng(seed)
    cost = rng.integers(1, 10, size=n_sets).astype(float)

    # Coverage matrix: A[e, s] = 1 if set s covers element e
    A_cov = (rng.random((n_elements, n_sets)) < density).astype(float)
    # Ensure each element is covered by at least one set
    for e in range(n_elements):
        if A_cov[e].sum() == 0:
            A_cov[e, rng.integers(n_sets)] = 1.0

    # Convert >= constraints to <=: -A x <= -1
    A_ub = -A_cov
    b_ub = -np.ones(n_elements)

    int_vars = set(range(n_sets))
    return ILPInstance(
        c=cost, A_ub=A_ub, b_ub=b_ub,
        lb=np.zeros(n_sets), ub=np.ones(n_sets),
        int_vars=int_vars,
        name=f"set_cover_{n_elements}x{n_sets}",
    )


def generate_max_independent_set(
    n_nodes: int = 15,
    edge_prob: float = 0.3,
    seed: int | None = None,
) -> ILPInstance:
    """
    Max Independent Set:  max  1^T x  (min -1^T x)
                          s.t. x_i + x_j <= 1  for each edge (i,j)
                               x in {0,1}^n
    """
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_prob:
                edges.append((i, j))

    if not edges:
        # Add a single edge to avoid trivial case
        edges.append((0, 1))

    n_edges = len(edges)
    A = np.zeros((n_edges, n_nodes))
    for k, (i, j) in enumerate(edges):
        A[k, i] = 1.0
        A[k, j] = 1.0
    b = np.ones(n_edges)
    c = -np.ones(n_nodes)  # maximization -> minimization

    int_vars = set(range(n_nodes))
    return ILPInstance(
        c=c, A_ub=A, b_ub=b,
        lb=np.zeros(n_nodes), ub=np.ones(n_nodes),
        int_vars=int_vars,
        name=f"mis_{n_nodes}",
    )


def generate_dataset(
    n_instances: int,
    n_vars_range: tuple = (10, 30),
    n_constrs_range: tuple = (5, 20),
    density: float = 0.4,
    problem_types: tuple = ("random", "knapsack", "set_cover", "mis"),
    seed: int = 42,
) -> list:
    """Generate a mixed dataset of ILP instances."""
    rng = np.random.default_rng(seed)
    instances = []

    generators = {
        "random": lambda s: generate_random_binary_ilp(
            n_vars=int(rng.integers(*n_vars_range)),
            n_constrs=int(rng.integers(*n_constrs_range)),
            density=density,
            seed=s,
        ),
        "knapsack": lambda s: generate_knapsack(
            n_items=int(rng.integers(*n_vars_range)),
            seed=s,
        ),
        "set_cover": lambda s: generate_set_cover(
            n_elements=int(rng.integers(5, 15)),
            n_sets=int(rng.integers(*n_vars_range)),
            density=density,
            seed=s,
        ),
        "mis": lambda s: generate_max_independent_set(
            n_nodes=int(rng.integers(*n_vars_range)),
            seed=s,
        ),
    }

    seeds = rng.integers(0, 10**6, size=n_instances)
    for i in range(n_instances):
        ptype = problem_types[i % len(problem_types)]
        inst = generators[ptype](int(seeds[i]))
        instances.append(inst)

    return instances
