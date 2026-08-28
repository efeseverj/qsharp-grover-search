namespace GroverSearch {
    import Std.Diagnostics.DumpMachine;
    import Std.Measurement.MResetEachZ;

    /// Prepare the uniform superposition of all computational basis states.
    operation PrepareUniform(register : Qubit[]) : Unit is Adj + Ctl {
        for qubit in register {
            H(qubit);
        }
    }

    /// Flip only the selected amplitude. Target bits follow q0 q1 q2 order.
    operation MarkTarget(register : Qubit[], target : Bool[]) : Unit is Adj + Ctl {
        if Length(register) != 3 {
            fail "MarkTarget requires exactly three qubits.";
        }
        if Length(target) != 3 {
            fail "The target must contain exactly three bits.";
        }
        // Map each zero in the target to one, apply CCZ, then uncompute.
        // For target 101 only the middle qubit needs an X gate.
        within {
            for index in 0..2 {
                if not target[index] {
                    X(register[index]);
                }
            }
        } apply {
            Controlled Z([register[0], register[1]], register[2]);
        }
    }

    /// Compatibility wrapper for the original |101> experiment.
    operation Mark101(register : Qubit[]) : Unit is Adj + Ctl {
        MarkTarget(register, [true, false, true]);
    }

    /// Implement I - 2|s><s|, where |s> is the uniform superposition.
    /// This is minus the conventional diffuser; the global sign does not
    /// change measurement probabilities in this (uncontrolled) algorithm.
    operation Diffusion(register : Qubit[]) : Unit is Adj + Ctl {
        if Length(register) != 3 {
            fail "Diffusion requires exactly three qubits.";
        }
        within {
            Adjoint PrepareUniform(register);
            for qubit in register {
                X(qubit);
            }
        } apply {
            Controlled Z([register[0], register[1]], register[2]);
        }
    }

    /// Prepare a configurable-target Grover state before measurement.
    operation PrepareGroverForTarget(register : Qubit[], iterations : Int, target : Bool[]) : Unit is Adj + Ctl {
        if Length(register) != 3 {
            fail "PrepareGroverForTarget requires exactly three qubits.";
        }
        if Length(target) != 3 {
            fail "The target must contain exactly three bits.";
        }
        if iterations < 0 {
            fail "The iteration count must be non-negative.";
        }
        PrepareUniform(register);
        // Q#'s 1..0 range is empty, so zero iterations is a uniform baseline.
        for _ in 1..iterations {
            MarkTarget(register, target);
            Diffusion(register);
        }
    }

    /// Preserve the original entry point for existing callers and tests.
    operation PrepareGrover(register : Qubit[], iterations : Int) : Unit is Adj + Ctl {
        PrepareGroverForTarget(register, iterations, [true, false, true]);
    }

    /// One independent shot. MResetEachZ measures AND resets every qubit.
    operation RunGroverForTarget(iterations : Int, target : Bool[]) : Result[] {
        use register = Qubit[3];
        PrepareGroverForTarget(register, iterations, target);
        return MResetEachZ(register);
    }

    operation RunGrover(iterations : Int) : Result[] {
        return RunGroverForTarget(iterations, [true, false, true]);
    }

    /// Simulator-only diagnostic; never called by the normal experiment.
    operation DebugOracleForTarget(target : Bool[]) : Unit {
        if Length(target) != 3 {
            fail "The target must contain exactly three bits.";
        }
        use register = Qubit[3];
        PrepareUniform(register);
        Message("Uniform state before MarkTarget (labels: q0 q1 q2):");
        DumpMachine();
        MarkTarget(register, target);
        Message("After MarkTarget: only the selected amplitude has a minus sign.");
        DumpMachine();
        ResetAll(register);
    }

    operation DebugOracle() : Unit {
        DebugOracleForTarget([true, false, true]);
    }

    @EntryPoint()
    operation Main() : Result[] {
        return RunGrover(2);
    }
}
