CARRIER_FRONT_RULE("diagonal-product-mixer-recognition","diagonal-product-mixer",representation,deferred,recognize_diagonal_product_mixer)
CARRIER_MIDDLE_RULE("diagonal-product-mixer-lowering","diagonal-product-mixer",contraction,deferred,lowering,operations,lower_diagonal_mixer)
CARRIER_EXECUTION_RULE("diagonal-product-mixer-execution","diagonal-product-mixer",contraction,individual,diagonal_mixer,bind_diagonal_mixer)
