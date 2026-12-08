CARRIER_FRONT_RULE("boundary-phase-recognition", "boundary-phase", representation, deferred, recognize_boundary_phase)
CARRIER_MIDDLE_RULE("boundary-phase-lowering", "boundary-phase", contraction, deferred, lowering, operations, lower_boundary_phase)
CARRIER_NETWORK_RULE("boundary-phase-execution", "boundary-phase", contraction, deferred, boundary_phase, bind_factor_slice)
