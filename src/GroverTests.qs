namespace GroverTests {
    import Std.Diagnostics.CheckAllZero;
    import Std.Diagnostics.Fact;
    import GroverSearch.PrepareUniform;
    import GroverSearch.Mark101;
    import GroverSearch.MarkTarget;
    import GroverSearch.Diffusion;

    /// Treat q0 as the most significant bit, matching the experiment labels.
    operation PrepareBasis(register : Qubit[], value : Int) : Unit is Adj + Ctl {
        for index in 0..2 {
            if (value &&& (1 <<< (2 - index))) != 0 {
                X(register[index]);
            }
        }
    }

    function TargetBits(value : Int) : Bool[] {
        return [(value &&& 4) != 0, (value &&& 2) != 0, (value &&& 1) != 0];
    }

    @Test()
    operation TestAllTargetsPreserveBasisStates() : Unit {
        for target in 0..7 {
            for value in 0..7 {
                use register = Qubit[3];
                PrepareBasis(register, value);
                MarkTarget(register, TargetBits(target));
                Adjoint PrepareBasis(register, value);
                Fact(CheckAllZero(register), $"Target {target}: oracle changed basis {value}.");
                ResetAll(register);
            }
        }
    }

    @Test()
    operation TestAllTargetsRelativePhase() : Unit {
        for target in 0..7 {
            use register = Qubit[3];
            PrepareBasis(register, target);
            // Interfere the selected state with its last-bit complement.
            H(register[2]);
            MarkTarget(register, TargetBits(target));
            H(register[2]);
            X(register[2]);
            Adjoint PrepareBasis(register, target);
            Fact(CheckAllZero(register), $"Target {target}: relative-phase check failed.");
            ResetAll(register);
        }
    }

    @Test()
    operation TestOraclePreservesBasisStates() : Unit {
        for value in 0..7 {
            use register = Qubit[3];
            PrepareBasis(register, value);
            Mark101(register);
            Adjoint PrepareBasis(register, value);
            Fact(CheckAllZero(register), $"Oracle changed the basis bits of {value}.");
            ResetAll(register);
        }
    }

    @Test()
    operation TestOracleRelativePhase() : Unit {
        use register = Qubit[3];
        X(register[0]);
        X(register[2]);
        H(register[1]); // (|101> + |111>) / sqrt(2)
        Mark101(register); // (-|101> + |111>) / sqrt(2)
        H(register[1]); // -|111>: interference makes the phase observable.
        for qubit in register {
            X(qubit);
        }
        Fact(CheckAllZero(register), "Oracle did not produce the expected relative phase.");
        ResetAll(register);
    }

    @Test()
    operation TestDiffusionPreservesUniformState() : Unit {
        use register = Qubit[3];
        PrepareUniform(register);
        Diffusion(register); // -|s>, physically equivalent to |s>.
        Adjoint PrepareUniform(register);
        Fact(CheckAllZero(register), "Diffusion changed the uniform state beyond global phase.");
        ResetAll(register);
    }
}
