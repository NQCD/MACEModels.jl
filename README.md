# MACEModels.jl

[![Build Status](https://github.com/alexsp32/MACEModel.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/alexsp32/MACEModel.jl/actions/workflows/CI.yml?query=branch%3Amain)

This package provides an interface between NQCModels.jl and the MACE code, allowing for the use of pre-trained models for dynamics simulations. By reducing the number of copying operations between the two packages, performance is very slightly improved, while also enabling automatic setup of the Julia-Python interface through CondaPkg.jl. 

**The current version of this package uses MACE v0.3.13 to evaluate models. Any models trained on later versions may lead to unexpected or incorrect results.**

Currently, only the evaluation of forces and energies is supported. Models that yield additional information might cause errors. 

## AtomsBase and AtomsCalculators

Construct a model from an AtomsBase system and evaluate its energy and forces:

```julia
using MACEModels, AtomsBase, AtomsCalculators, Unitful

system = isolated_system([:H => [0.0, 0.0, 0.0]u"Å",
                          :H => [0.0, 0.0, 0.74]u"Å"])
model = MACEModel(system, ["model.model"]; device="cpu")
energy = AtomsCalculators.potential_energy(system, model)
forces = AtomsCalculators.forces(system, model)
```

For a boxed system, `MACEModel(atoms, cell_vectors, periodicity, model_paths; kwargs...)`
also accepts the inputs to `AtomsBase.atomic_system`. The calculator uses the
species, positions, and cell of the system supplied for each evaluation. The
`mobile_atoms` constructor keyword restricts the returned forces as in NQCModels.
The default all-mobile selection applies to every atom in each evaluated system;
explicit subsets must contain valid indices for that system.
