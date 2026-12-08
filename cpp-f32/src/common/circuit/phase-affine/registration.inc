CARRIER_FRONT_RULE("phase-affine-recognition", "phase-affine", representation, deferred, PhaseSliceRecognition::apply)
CARRIER_MIDDLE_RULE("phase-affine-lowering", "phase-affine", contraction, deferred, lowering, operations, lower_phase_rule)
CARRIER_MIDDLE_RULE("phase-affine-lifting", "phase-affine", contraction, deferred, lifting, phase, lift_phase_rule)
CARRIER_BACK_RULE("phase-affine-execution", "phase-affine", contraction, deferred, diagonal, bind_diagonal_slice)
