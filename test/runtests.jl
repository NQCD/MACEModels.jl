using MACEModels
using PythonCall
using ProgressMeter
using NQCDynamics, NQCModels, NQCBase, NQCDInterfASE
using AtomsBase, AtomsCalculators, Unitful, UnitfulAtomic
using Test

@info "Loading python modules - if things fail here, check CondaPkg is working, and whether MACE has had any changes."
ase_io = pyimport("ase.io")
mc = pyimport("mace.calculators")
model_path = "$(@__DIR__)/test_model/MACE_model_swa.model"
mace_calc_small = mc.MACECalculator(
    model_paths=[model_path],
    device="cpu",
    default_dtype="float32"
)
ase_structure = ase_io.read("$(@__DIR__)/test_model/h2cu_diffusion_desorption_validation.xyz", index=0)
ase_structure.calc = mace_calc_small
mace_model_ase = ClassicalASEModel(ase_structure)

@info "Checking PyTorch backends."
torch = pyimport("torch")

cuda_avail = pyconvert(Bool, torch.backends.cuda.is_built())
#=
if cuda_avail
	using CUDA
end
=#
mps_avail = pyconvert(Bool, torch.backends.mps.is_built())

structures = read_extxyz("$(@__DIR__)/test_model/h2cu_diffusion_desorption_validation.xyz", :)
structures_to_test = first(structures, 3000)

@info "Available PyTorch backends:" CUDA = cuda_avail MPS = mps_avail

@info "Now entering package tests."
@testset "Model loading" begin
    # Write your tests here.
    for backend in ["cpu"]
        MACEModel(
            structures[1].atoms,
            structures[1].cell,
            [model_path];
            default_dtype=Float32,
            device=backend
        )
    end
end

@testset "Model inference" begin
    model = MACEModel(
        structures[1].atoms,
        structures[1].cell,
        [model_path];
        default_dtype=Float32,
        device="cpu",
        batch_size=10, # This ensures batching and un-batching operations work as well.
    )
    @info "Evaluating structures using MACEModels.predict!()"
    mace_prediction = @time MACEModels.predict(
        model,
        [s.atoms for s in structures_to_test],
        [s.positions for s in structures_to_test],
        [s.cell for s in structures_to_test],
    )
    energies_macemodels = MACEModels.get_energy_mean(mace_prediction)
    forces_macemodels = MACEModels.get_forces_mean(mace_prediction)
    @info "Evaluating ase calculator using NQCModels - Check NQCDInterfASE.jl if something breaks here. "
    energies_mace = @showprogress [NQCModels.potential(mace_model_ase, st.positions) for st in structures_to_test] # energies in a.u. from ASE calculator.
    forces_mace = @showprogress [-NQCModels.derivative(mace_model_ase, st.positions) for st in structures_to_test] # forces in a.u. from ASE calculator.
    @info "Checking equality to within 1e-5"
    compare_energies = isapprox.(energies_mace, energies_macemodels; atol=1e-5)
    for energy in compare_energies
        @test energy
    end
    for forces in zip(forces_mace, forces_macemodels)
        compare = isapprox.(forces...; atol=1e-5)
        for i in eachindex(compare)
            @test compare[i]
        end
    end

    @testset "AtomsBase and AtomsCalculators" begin
        st = structures[1]
        system = NQCBase.System(st.atoms, st.positions, st.cell)
        atoms = collect(system)
        box = AtomsBase.cell_vectors(system)
        pbcs = AtomsBase.periodicity(system)
        ab_model = MACEModel(system, [model_path]; device="cpu", batch_size=2)
        @test ab_model.atoms == st.atoms
        @test ab_model.cell.vectors ≈ st.cell.vectors
        @test ab_model.cell.periodicity == st.cell.periodicity
        @test ab_model.mobile_atoms == collect(1:length(system))
        @test ab_model.batch_size == 2

        partial = AtomsBase.atomic_system(atoms, box, (true, false, true))
        fixed_model = MACEModel(atoms, box, (true, false, true), [model_path];
                                device="cpu", mobile_atoms=[1])
        @test fixed_model.cell.periodicity == [true, false, true]
        @test fixed_model.mobile_atoms == [1]
        fixed_forces = austrip.(reduce(hcat, AtomsCalculators.forces(partial, fixed_model)))
        @test fixed_forces[:, 2:end] == zeros(size(fixed_forces[:, 2:end]))
        @test fixed_forces ≈ -NQCModels.derivative(fixed_model, NQCBase.Position(partial))

        isolated = NQCBase.System(st.atoms, st.positions, InfiniteCell())
        isolated_model = MACEModel(isolated, [model_path]; device="cpu")
        @test isolated_model.cell isa InfiniteCell

        changed_atoms = copy(atoms)
        changed_atoms[1] = AtomsBase.Atom(:H, AtomsBase.position(system, 1))
        changed_species = AtomsBase.atomic_system(changed_atoms, box, pbcs)
        changed_cell = AtomsBase.atomic_system(atoms, 0.8 .* box, pbcs)
        moved = NQCBase.System(st.atoms, structures[2].positions, st.cell)

        for sys in (system, moved, partial, changed_cell, changed_species, isolated)
            # Start from identical positions but the original species and cell.
            AtomsCalculators.potential_energy(system, ab_model)
            energy = austrip(AtomsCalculators.potential_energy(sys, ab_model))
            forces = austrip.(reduce(hcat, AtomsCalculators.forces(sys, ab_model)))

            # Force an independent evaluation through the NQCModels interface.
            empty!(ab_model.last_eval_cache.input_structures)
            expected_energy = NQCModels.potential(ab_model, NQCBase.Atoms(sys),
                                                  NQCBase.Position(sys), NQCBase.Cell(sys))
            expected_forces = -NQCModels.derivative(ab_model, NQCBase.Atoms(sys),
                                                    NQCBase.Position(sys), NQCBase.Cell(sys))
            @test energy ≈ expected_energy
            @test forces ≈ expected_forces
        end
        @test austrip(AtomsCalculators.potential_energy(system, ab_model)) ≈ energies_mace[1] atol=1e-5
        @test austrip.(reduce(hcat, AtomsCalculators.forces(system, ab_model))) ≈ forces_mace[1] atol=1e-5

        shorter = AtomsBase.atomic_system(atoms[1:end-1], box, pbcs)
        extra_atom = AtomsBase.Atom(:H, AtomsBase.position(system, 1) .+ [0.0, 0.0, 3.0]u"Å")
        longer = AtomsBase.atomic_system([atoms; extra_atom], box, pbcs)
        for sys in (shorter, longer)
            computed = AtomsCalculators.forces(sys, ab_model)
            expected = MACEModels.get_forces_mean(ab_model.last_eval_cache)
            @test austrip.(reduce(hcat, computed)) ≈ expected
            buffer = zero.(computed)
            @test AtomsCalculators.forces!(buffer, sys, ab_model) ≈ computed
            @test AtomsCalculators.calculate(AtomsCalculators.Forces(), sys, ab_model).forces ≈ computed
            @test AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, ab_model).energy ≈
                  AtomsCalculators.potential_energy(sys, ab_model)
        end
        fixed_model.mobile_atoms[1] = length(system)
        @test_throws ArgumentError AtomsCalculators.forces(shorter, fixed_model)
    end
end

#= Remove temporarily for now
if cuda_avail
	mace_calc_small = mc.MACECalculator(
		model_paths=["$(@__DIR__)/test_model/MACE_model_swa.model"],
		device="cuda",
		default_dtype="float32"
	)
	ase_structure = ase_io.read("$(@__DIR__)/test_model/h2cu_diffusion_desorption_validation.xyz", index=0)
	ase_structure.calc = mace_calc_small
	mace_model_ase = ClassicalASEModel(ase_structure)
	model = MACEModel(
		structures[1],
		structures[3],
		[model_path];
		default_dtype = Float32,
		device = "cuda",
		batch_size = 25, # This ensures batching and un-batching operations work as well.
	)
	@info "Evaluating structures using MACEModels.predict!()"
	mace_prediction = MACEModels.predict(
		model,
		structures[1],
		structures_to_test,
		structures[3]
	)
	energies_macemodels = MACEModels.get_energy_mean(mace_prediction)
	forces_macemodels = MACEModels.get_forces_mean(mace_prediction)
	@info "Evaluating ase calculator using NQCModels - Check NQCDInterfASE.jl if something breaks here. "
	energies_mace = @showprogress [NQCModels.potential(mace_model_ase, pos) for pos in structures_to_test] # energies in a.u. from ASE calculator.
	forces_mace = @showprogress [NQCModels.derivative(mace_model_ase, pos) for pos in structures_to_test] # forces in a.u. from ASE calculator.
	@info "Checking equality to within 1e-5"
	@. @test "Energies" isapprox(energies_mace, energies_macemodels; atol = 1e-5)
	for forces in zip(forces_mace, forces_macemodels)
		@. @test "Forces" isapprox(forces...; atol=1e-5)
	end
end
=#
