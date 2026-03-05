from Fluids import LiBrSol
import CoolProp.CoolProp as CP
import numpy
import sys


def base_model_H2OLiBr_AHT(T, p, h, m, eta, Q, HX, s):
    """
    # Function Base Model H2OLiBr_AHT (Absorptionswärmetransformator - AHT)
    """
    # -----------------------------------------------------------------------  #
    # # Definition of constants
    # ------------------------Necessary Constants----------------------------  #
    M_LiBr = 0.08685                 # [kg/mol]
    M_H2O = 0.018015268              # [kg/mol]
    # -----------------------------------------------------------------------  #
    # # Initialisation of variable classes for storing calculatioin results
    # -----------------------------------------------------------------------  #
    class var:
        i = 0
    x = var()
    w = var()
    rho = var()
    v = var()
    cp = var()
    PP = var()
    # ---------------------------CALCULATION---------------------------------  #
    # # Calculate pressures
    p.evap = CP.PropsSI('P', 'T', T.evap, 'Q', 1, 'Water')
    p.cond = CP.PropsSI('P', 'T', T.cond, 'Q', 0, 'Water')
    # ----------------------------------------------------------------------- #
    # # Poor solution (Low ref. concentration)
    # Desorber
    x.LiBr_poor = LiBrSol.Calc_X_from_T_p_satLiBrSol_Patek(T.sol_des_out, p.cond)
    x.H2O_poor = 1 - x.LiBr_poor
    w.LiBr_poor = x.LiBr_poor * M_LiBr / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)
    w.H2O_poor = 1 - w.LiBr_poor
    h.sol_des_out_mol = LiBrSol.Calc_h_from_T_X_LiBrSol_Patek(T.sol_des_out, x.LiBr_poor)
    h.sol_des_out = h.sol_des_out_mol / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)
    rho.sol_des_out_mol = LiBrSol.Calc_rho_from_T_X_LiBrSol_Patek(T.sol_des_out, x.LiBr_poor)
    rho.sol_des_out = rho.sol_des_out_mol*(x.LiBr_poor*M_LiBr + x.H2O_poor * M_H2O)
    v.sol_des_out = 1 / rho.sol_des_out
    # ----------------------------------------------------------------------- #
    # Prohibit crystallization in SHEX - necessary condensation pressure increase
    T.sol_pump_out = T.sol_des_out   # Is assumed to be isothermal
    # SHEX
    if (T.sol_pump_out + HX.T_PP_SHEX) < T.sol_abs_out:
        T.sol_valve_in = T.sol_pump_out + HX.T_PP_SHEX
    else:
        T.sol_valve_in = T.sol_abs_out
    w.cr = LiBrSol.crystallization_H2OLiBr("T", T.sol_valve_in)
    x.cr = w.cr / M_LiBr / (w.cr / M_LiBr + (1 - w.cr) / M_H2O)
    p.cr = LiBrSol.Calc_p_from_T_X_LiBrSol_Patek(T.sol_abs_out, x.cr)
    if p.evap < p.cr:
        p.evap = p.cr + 10   # Prevent calculation error and add safety
        T.evap = CP.PropsSI('T', 'Q', 0, 'P', p.evap, 'Water')
    # -----------------------------------------------------------------------  #
    # Pump Solution
    w.pump_sol = v.sol_des_out * (p.evap - p.cond)
    h.sol_pump_out = h.sol_des_out + w.pump_sol / eta.pump
    # ------------------------------------------------------------------------ #
    # # Refrigerant line
    # Desorber
    T.ref_des_out = T.sol_des_out - HX.dT_ref_des
    h.ref_des_out = CP.PropsSI('H', 'T', T.ref_des_out, 'P', p.cond, 'Water')
    # Condenser
    T.ref_cond_in = T.ref_des_out
    h.ref_cond_in = h.ref_des_out
    if T.ext_cond_in + HX.T_PP_cond < T.cond:
        T.ref_cond_out = T.ext_cond_in + HX.T_PP_cond   # Sub-cooling as low as possible
        h.ref_cond_out = CP.PropsSI('H', 'P', p.cond, 'T', T.ref_cond_out, 'Water')
    else:
        T.ref_cond_out = T.cond
        h.ref_cond_out = CP.PropsSI('H', 'P', p.cond, 'Q', 0, 'Water')
    # -----------------------------------------------------------------------  #
    # Pump Refrigerant
    rho.ref_cond_out = CP.PropsSI('D', 'P', p.cond, 'Q', 0, 'Water')
    v.ref_cond_out = 1 / rho.ref_cond_out
    w.pump_ref = v.ref_cond_out * (p.evap - p.cond)
    h.ref_pump_out = h.ref_cond_out + w.pump_ref / eta.pump
    # ------------------------------------------------------------------------ #
    # Evaporator
    T.ref_pump_out = CP.PropsSI('T', 'H', h.ref_pump_out, 'P', p.evap, 'Water')
    h.ref_evap_in = h.ref_pump_out
    T.ref_evap_in = CP.PropsSI('T', 'H', h.ref_evap_in, 'P', p.evap, 'Water')
    T.ref_evap_out = T.evap
    h.ref_evap_out = CP.PropsSI('H', 'P', p.evap, 'Q', 1, 'Water')
    # Sub-cooler (heat capacity of steam lower than liquid)
    if(T.ref_cond_out - HX.T_PP_RHEX) > T.ref_evap_out:
        T.ref_abs_in = T.ref_cond_out - HX.T_PP_RHEX
        h.ref_abs_in = CP.PropsSI('H', 'T', T.ref_abs_in, 'P', p.evap, 'Water')
    else:
        T.ref_abs_in = T.ref_evap_out
        h.ref_abs_in = h.ref_evap_out
    # ------------------------------------------------------------------------ #
    # # Rich solution (High ref. concentration)
    # Absorber
    x.LiBr_rich = LiBrSol.Calc_X_from_T_p_satLiBrSol_Patek(T.sol_abs_out, p.evap)
    x.H2O_rich = 1 - x.LiBr_rich
    w.LiBr_rich = x.LiBr_rich * M_LiBr / (x.LiBr_rich * M_LiBr + x.H2O_rich * M_H2O)
    w.H2O_rich = 1 - w.LiBr_rich
    h.sol_abs_out_mol = LiBrSol.Calc_h_from_T_X_LiBrSol_Patek(T.sol_abs_out, x.LiBr_rich)
    h.sol_abs_out = h.sol_abs_out_mol / (x.LiBr_rich * M_LiBr + x.H2O_rich * M_H2O)
    rho.sol_abs_out_mol = LiBrSol.Calc_rho_from_T_X_LiBrSol_Patek(T.sol_abs_out, x.LiBr_rich)
    rho.sol_abs_out = rho.sol_abs_out_mol*(x.LiBr_rich*M_LiBr + x.H2O_rich * M_H2O)
    v.sol_abs_out = 1 / rho.sol_abs_out
    # Assuming constant heat capacity
    cp.sol_abs_out_mol = LiBrSol.Calc_cp_from_T_X_LiBrSol_Patek(T.sol_abs_out, x.LiBr_rich)
    cp.sol_abs_out = cp.sol_abs_out_mol / (x.LiBr_rich * M_LiBr + x.H2O_rich * M_H2O)
    h.sol_valve_in = h.sol_abs_out + cp.sol_abs_out * (T.sol_valve_in - T.sol_abs_out)
    # -----------------------------------------------------------------------  #
    # # Energy balances and mass conservation
    # Solve system of linear equations (energy conservation, mass conservation)
    # Solution vector: m_sol_rich, m_ref, m_sol_poor
    match s.requirement:
        case 'Q_abs':
            # Absorber duty specified: Q.dec equals Q.abs
            A = numpy.array([[-h.sol_valve_in,   h.ref_abs_in,     h.sol_pump_out],
                             [w.H2O_rich,       -1,                 -w.H2O_poor],
                             [1,                -1,                 -1]])
            b = numpy.array([Q.dec,            0,                  0])
        case 'Q_des_evap':
            A = numpy.array([[h.sol_valve_in,  (-h.ref_des_out + (h.ref_evap_out - h.ref_evap_in)),  -h.sol_des_out],
                             [w.H2O_rich,       -1,                                                   -w.H2O_poor],
                             [1,                -1,                                                   -1]])
            b = numpy.array([-Q.dec,             0,                                                  0])
        case _:
            sys.exit('AHT requirement is not defined properly. Use Q_abs or Q_des_evap')
    # Solve linear system of equations
    y = numpy.linalg.solve(A, b)
    m.sol_rich = y[0]
    m.ref = y[1]
    m.sol_poor = y[2]
    # ----------------------------------------------------------------------- #
    # # Check
    # Refrigerant concentrations
    if w.H2O_rich < w.H2O_poor:
        sys.exit("w_H2O_rich < w_H2O_poor")
    if w.H2O_rich < 0:
        sys.exit("w_H2O_rich < 0")
    if w.H2O_poor < 0:
        sys.exit("w_H2O_poor < 0")
    if (w.H2O_rich - w.H2O_poor) < 0.005:
        sys.exit("w_H2O_rich - w_H2O_poor < 0.005")
    # Mass flow
    if m.ref < 0 or m.sol_poor < 0 or m.sol_rich < 0:
        sys.exit("mass flow is negativ")
    # # Crystallization and Violation where Patek is used
    # Weak Solution
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_rich, T.sol_abs_out, "Absorber exit")
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_rich, T.sol_valve_in, "Pump exit")
    # Strong solution
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_poor, T.sol_des_out, "Desorber exit")
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_poor, T.sol_pump_out, "SHEX exit poor sol.")
    # Rich solution after SHEX
    Q.SHEX = (h.sol_abs_out - h.sol_valve_in) * m.sol_rich
    h.sol_abs_in = h.sol_pump_out + Q.SHEX / m.sol_poor
    cp.sol_pump_out_mol = LiBrSol.Calc_cp_from_T_X_LiBrSol_Patek(T.sol_pump_out, x.LiBr_poor)
    cp.sol_pump_out = cp.sol_pump_out_mol / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)
    T.sol_abs_in = T.sol_pump_out + (h.sol_abs_in - h.sol_pump_out) / cp.sol_pump_out
    # Poor solution after valve
    h.sol_des_in = h.sol_valve_in
    T.sol_des_in = T.sol_valve_in
    # ----------------------------------------------------------------------- #
    # Checken
    # ----------------------------------------------------------------------- #
    # # Post processing
    # Fluxes over system boundary
    Q.cond = m.ref * (h.ref_cond_out - h.ref_cond_in)
    # PP.W_pump_ref = m.ref * (h.ref_pump_out - h.ref_cond_out)
    PP.W_pump_ref = m.ref * w.pump_ref
    Q.evap = m.ref * (h.ref_evap_out - h.ref_evap_in)
    Q.abs = m.sol_rich * h.sol_abs_out - m.ref * h.ref_abs_in - m.sol_poor * h.sol_abs_in
    PP.W_pump_sol = m.sol_poor * (h.sol_pump_out - h.sol_des_out)
    Q.des = m.ref * h.ref_des_out + m.sol_poor * h.sol_des_out - m.sol_rich * h.sol_des_in
    # Heat Exchanger
    Q.SHEX = m.sol_rich * (h.sol_valve_in - h.sol_abs_out)
    # Q.RHEX = m.ref * (h.ref_abs_in - h.ref_evap_out)
    # h.RHEXideal = CP.PropsSI('H', 'T', T.ref_cond_out, 'P', p.evap, 'Water')
    # eta.RHEX = (h.ref_abs_in - h.ref_evap_out) / (h.RHEXideal - h.ref_evap_out)
    eta.SHEX = (h.sol_abs_in - h.sol_pump_out) / (h.sol_abs_out - h.sol_pump_out)
    # COP
    PP.COP = -Q.abs / (Q.des + Q.evap + PP.W_pump_sol + PP.W_pump_ref)
    # Reversible COP
    # Thermodynamic average temperatures
    # Desorber
    s.sol_des_in = LiBrSol.Calc_s_from_T_X_LiBrSol_Patek(T.sol_des_in, x.LiBr_rich) / (x.LiBr_rich * M_LiBr + x.H2O_rich * M_H2O)
    s.sol_des_out = LiBrSol.Calc_s_from_T_X_LiBrSol_Patek(T.sol_des_out, x.LiBr_poor) / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)
    s.ref_des_out = CP.PropsSI('S', 'T', T.ref_des_out, 'P', p.cond, 'Water')
    # Evaporator
    s.ref_evap_in = CP.PropsSI('S', 'H', h.ref_evap_in, 'P', p.evap, 'Water')
    s.ref_evap_out = CP.PropsSI('S', 'H', h.ref_evap_out, 'P', p.evap, 'Water')
    T.des_evap_thermo_ave = (Q.des + Q.evap) / (((m.ref * s.ref_des_out + m.sol_poor * s.sol_des_out) - m.sol_rich * s.sol_des_in) + (m.ref * (s.ref_evap_out - s.ref_evap_in)))
    # Condenser
    s.ref_cond_in = CP.PropsSI('S', 'H', h.ref_cond_in, 'P', p.cond, 'Water')
    s.ref_cond_out = CP.PropsSI('S', 'H', h.ref_cond_out, 'P', p.cond, 'Water')
    T.cond_thermo_ave = Q.cond / (m.ref * (s.ref_cond_out - s.ref_cond_in))
    # Absorber
    s.sol_abs_in = LiBrSol.Calc_s_from_T_X_LiBrSol_Patek(T.sol_abs_in, x.LiBr_poor) / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)   # not accurate since solution can be sub-cooled
    s.sol_abs_out = LiBrSol.Calc_s_from_T_X_LiBrSol_Patek(T.sol_abs_out, x.LiBr_poor) / (x.LiBr_poor * M_LiBr + x.H2O_poor * M_H2O)
    s.ref_abs_in = CP.PropsSI('S', 'H', h.ref_abs_in, 'P', p.evap, 'Water')
    T.abs_thermo_ave = Q.abs / (m.sol_rich * s.sol_abs_out - m.sol_poor * s.sol_abs_in - m.ref * s.ref_abs_in)
    # COP_rev (J. Albers, TU Berlin)
    PP.COP_rev = ((T.des_evap_thermo_ave - T.cond_thermo_ave) / T.des_evap_thermo_ave) * (T.abs_thermo_ave / (T.abs_thermo_ave - T.cond_thermo_ave))
    # Thermodynamische Güte (J. Albers)
    PP.zeta_thermodynamic = PP.COP / PP.COP_rev
    # Throttle loss
    # PP.my_throttle = CP.PropsSI('Q', 'H', h.ref_valve_in, 'P', p.evap, 'Water')
    # Circulation
    PP.f = m.sol_rich / m.ref
    # Energy balance
    PP.energyBalance = Q.des + Q.evap + PP.W_pump_sol + Q.cond + Q.abs + PP.W_pump_ref
    # Mass balance
    PP.massBalance = m.ref + m.sol_poor - m.sol_rich
    # ----------------------------------------------------------------------- #
    # # Crystallization and Violation where Patek is used
    # Weak Solution
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_rich, T.sol_des_in, "Valve exit")
    # Strong solution
    LiBrSol.checkForViolation_H2OLiBr(w.LiBr_poor, T.sol_abs_in, "SHEX exit rich sol.")
    # Energy and mass balance
    if abs(PP.energyBalance) > 0.1:
        sys.exit("Energy is not conserved")
    if abs(PP.massBalance) > 1:
        sys.exit("Mass is not conserved")
    # ----------------------------------------------------------------------- #
    return T, p, h, m, w, eta, Q, PP, s