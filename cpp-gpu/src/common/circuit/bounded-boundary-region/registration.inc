CARRIER_FRONT_RULE("bounded-region-recognition","bounded-boundary-region",representation,deferred,recognize_bounded_region)
CARRIER_MIDDLE_RULE("bounded-region-lifting","bounded-boundary-region",contraction,deferred,lifting,operations,lift_bounded_region)
CARRIER_MIDDLE_RULE("bounded-region-composition","bounded-boundary-region",contraction,deferred,lifting,composite,lift_bounded_region)
CARRIER_NETWORK_RULE("bounded-region-execution","bounded-boundary-region",contraction,deferred,tensor,bind_factor_slice)
