CARRIER_FRONT_RULE("low-rank-pair-recognition","low-rank-pair",representation,deferred,recognize_low_rank_pair)
CARRIER_MIDDLE_RULE("low-rank-pair-lowering","low-rank-pair",contraction,deferred,lowering,operations,lower_low_rank_pair)
CARRIER_NETWORK_RULE("low-rank-pair-execution","low-rank-pair",contraction,deferred,factorized,bind_factor_slice)
