def classify_reservoir(
    initial_free_gas,
    aquifer_present,
    jamalbayli_classification=None,
    pressure_decline_pct=None,
    gor_change_pct=None,
    water_cut_change_pp=None
):
    """
    Rule-based reservoir drive mechanism classification.

    Returns:
        classification: Predicted drive mechanism.
        jamalbayli_validation: Explanation based on Jamalbayli
        indices and supporting reservoir behaviour.
    """

    validation = []

    # Case 1: Initial free gas is present
    if initial_free_gas:

        validation.append("Initial free gas is present.")

        if aquifer_present:
            validation.append(
                "An aquifer is configured in the reservoir model."
            )

            # Look for evidence of water influx and pressure support.
            pressure_supported = (
                pressure_decline_pct is not None
                and pressure_decline_pct <= 15
            )

            water_influx_supported = (
                water_cut_change_pp is not None
                and water_cut_change_pp > 0
            )

            if pressure_supported and water_influx_supported:
                validation.append(
                    f"Pressure declined by {pressure_decline_pct:.2f}%, "
                    "indicating relatively good pressure maintenance."
                )

                validation.append(
                    f"Water cut increased by {water_cut_change_pp:.2f} "
                    "percentage points, supporting water influx."
                )

                if gor_change_pct is not None:
                    validation.append(
                        f"GOR changed by {gor_change_pct:.2f}%."
                    )

                validation.append(
                    "The evidence supports contributions from both "
                    "the gas cap and aquifer."
                )

                classification = "Combination Drive"

            else:
                validation.append(
                    "The available production trends do not provide "
                    "sufficient evidence of significant aquifer support."
                )
                classification = "Unclassified"

        else:
            validation.append("No aquifer is configured.")

            gas_contribution_supported = (
                gor_change_pct is not None
                and gor_change_pct > 0
            )

            pressure_decline_supported = (
                pressure_decline_pct is not None
                and pressure_decline_pct > 15
            )

            if gas_contribution_supported:
                validation.append(
                    f"GOR increased by {gor_change_pct:.2f}%, "
                    "supporting increasing gas contribution."
                )

            if pressure_decline_supported:
                validation.append(
                    f"Reservoir pressure declined by "
                    f"{pressure_decline_pct:.2f}%."
                )

            if gas_contribution_supported and pressure_decline_supported:
                classification = "Gas Cap Drive"
            else:
                classification = "Unclassified"

        return {
            "classification": classification,
            "jamalbayli_validation": " ".join(validation)
        }

    # Case 2: No initial free gas is present
    validation.append("No initial free gas is present.")

    if jamalbayli_classification == "Active waterdrive":

        validation.append(
            "Jamalbayli indices indicate Active Waterdrive."
        )

        if water_cut_change_pp is not None:
            validation.append(
                f"Water cut increased by {water_cut_change_pp:.2f} "
                "percentage points."
            )

        if pressure_decline_pct is not None:
            validation.append(
                f"Reservoir pressure declined by "
                f"{pressure_decline_pct:.2f}%."
            )

        if gor_change_pct is not None:
            validation.append(
                f"GOR changed by {gor_change_pct:.2f}%."
            )

        classification = "Water Drive"

    elif jamalbayli_classification == "Depletion":

        validation.append(
            "Jamalbayli indices indicate Depletion."
        )

        if pressure_decline_pct is not None:
            validation.append(
                f"Reservoir pressure declined by "
                f"{pressure_decline_pct:.2f}%."
            )

        if gor_change_pct is not None:
            validation.append(
                f"GOR changed by {gor_change_pct:.2f}%."
            )

        classification = "Solution Gas Drive"

    elif (
        jamalbayli_classification
        == "Inconclusive (multiple classifications possible)"
    ):

        validation.append(
            "Jamalbayli indices are inconclusive because "
            "multiple classifications are possible."
        )

        pressure_decline_supported = (
            pressure_decline_pct is not None
            and pressure_decline_pct > 15
        )

        gor_increase_supported = (
            gor_change_pct is not None
            and gor_change_pct > 0
        )

        if pressure_decline_supported:
            validation.append(
                f"Reservoir pressure declined by "
                f"{pressure_decline_pct:.2f}%."
            )

        if gor_increase_supported:
            validation.append(
                f"GOR increased by {gor_change_pct:.2f}%, "
                "supporting solution gas liberation."
            )

        if pressure_decline_supported and gor_increase_supported:
            validation.append(
                "The production trends support Solution Gas Drive, "
                "although the Jamalbayli classification remains inconclusive."
            )
            classification = "Solution Gas Drive"

        else:
            validation.append(
                "The available evidence is insufficient for "
                "a definitive classification."
            )
            classification = "Unclassified"

    else:
        validation.append(
            "Jamalbayli indices do not provide a conclusive classification."
        )
        classification = "Unclassified"

    return {
        "classification": classification,
        "jamalbayli_validation": " ".join(validation)
    }