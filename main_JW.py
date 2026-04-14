"""Einstiegspunkt für die AWT-Simulation mit 8 primären Unbekannten.

Die Absorber-Spezifikation ist explizit wählbar:
- ABSORBER_SPEC_MODE = "m11"  -> m11_spec vorgeben, T12 wird berechnet
- ABSORBER_SPEC_MODE = "T12"  -> T12_spec_C vorgeben, m11 wird berechnet

Die Kreislaufskalierung ist explizit wählbar:
- CYCLE_SCALE_SPEC_MODE = "m6"   -> m6_spec vorgeben
- CYCLE_SCALE_SPEC_MODE = "Qabs" -> Qabs_spec_kW vorgeben, m6 wird berechnet
"""

from __future__ import annotations

import numpy as np

from simulation_JW import AWTInputs, print_summary, print_trace, solve_awt, trace_model

ABSORBER_SPEC_MODE = "m11"
#ABSORBER_SPEC_MODE = "T12"

CYCLE_SCALE_SPEC_MODE = "m6"
#CYCLE_SCALE_SPEC_MODE = "Qabs"


def build_example_inputs() -> AWTInputs:
    common_kwargs = dict(
        T_11_C=60, #135, 60
        T_13_C=60, #120, 60
        T_15_C=60, #120, 60
        T_17_C=20.0, #30, 20
        m_13=0.2, #4, 0.2
        m_15=0.2, #4, 0.2
        m_17=0.2, #4, 0.2
        UA_cond=1.0025, #10, 1.0025
        UA_evap=1.5079, #15, 1.5079
        UA_abs=1.5, #10, 1.5
        UA_des=2.4895, #25, 2.4895
        UA_shex=0.7584, #11.0109, 0.7584
        cp_w_kJkgK=4.2, #4.2
        desorber_vapor_superheat_K=0.0, #0
        absorber_spec_mode=ABSORBER_SPEC_MODE,
        cycle_scale_spec_mode=CYCLE_SCALE_SPEC_MODE,
    )

    spec_kwargs: dict[str, float] = {}

    if ABSORBER_SPEC_MODE == "m11":
        spec_kwargs["m11_spec"] = 0.2 # 4, 0.2
    elif ABSORBER_SPEC_MODE == "T12":
        spec_kwargs["T12_spec_C"] = 68.26 # 146, 80
    else:
        raise ValueError("ABSORBER_SPEC_MODE muss 'm11' oder 'T12' sein.")

    if CYCLE_SCALE_SPEC_MODE == "m6":
        spec_kwargs["m6_spec"] = 0.05 # 1, 0.05
    elif CYCLE_SCALE_SPEC_MODE == "Qabs":
        spec_kwargs["Qabs_spec_kW"] = 6.9 # 184, 6.9
    else:
        raise ValueError("CYCLE_SCALE_SPEC_MODE muss 'm6' oder 'Qabs' sein.")

    return AWTInputs(
        **common_kwargs,
        **spec_kwargs,
    )


if __name__ == "__main__":
    inputs = build_example_inputs()

    # Startvektor in der Reihenfolge:
    # [T8, T10, x3, x6, x20, T2, T4, beta]
    x0 = np.array(
        [
            305.45,    # T8  [K] 328.17, 305.45
            322.88,    # T10 [K] 374.24, 322,88
            0.149,       # x3  [-] 0.23312, 0.149
            0.163,       # x6  [-] 0.26933, 0.163
            0.155,      # x20 [-] 0.26367, 0.155
            329.97,    # T2  [K] 394.08, 329.97
            341.17,    # T4  [K] 422.82, 341.17
            0.1,       # beta [-] 0.142857, 0.1
        ],
        dtype=float,
    )

    trace = trace_model(x0, inputs)
    print_trace(trace)

    result = solve_awt(inputs, x0=x0)
    print_summary(result)
