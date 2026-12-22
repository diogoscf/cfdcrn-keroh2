from __future__ import annotations

import math
from typing import ClassVar, Final, override  # need override at runtime

from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import (
    SprayPropertiesBase,
    SprayReactorBase,
    SprayReactorNegativeError,
)
from CFDCRN_KeroH2.util import cache_keepsignature, config, profile_keepsignature

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import Float1DArr, MutSeqOrMemView


class SprayPropertiesMass(SprayPropertiesBase):
    """
    Class representing the properties of the spray in a reactor

    Attributes
    ----------
    T_liquid_rel : float
        Droplet temperature as a fraction of T_max
    m_liquid : float
        Total liquid mass (kg)
    r_droplet_mm : float
        Droplet radius (mm)
    T_max : float (default config.T_MAX)
        Maximum possible temperature of the reactor.
        Used to store T_liquid as a fraction to deal with bounds.
    """

    var_names = ("T_liquid_rel", "m_liquid", "r_droplet_mm")
    _disallow_posmliq_zerord = True  # disallow positive m_liquid with zero r_droplet (non-physical)

    @override
    def set_state_from_Tmr(self, Tl_init: float, ml_init: float, rd_init: float) -> None:
        self.Tl_init = Tl_init

        # store state as fractions to deal with bounds and small numbers
        T_liquid_rel = Tl_init / self.relative_factors[0]
        m_liq_rel = ml_init / self.relative_factors[1]
        r_droplet_rel = rd_init / self.relative_factors[2]

        self._state = (T_liquid_rel, m_liq_rel, r_droplet_rel)

    @override
    def _get_default_relative_factors(self) -> tuple[float, float, float]:
        return config.T_MAX, 1.0, self._r_droplet_conv

    @override
    def _set_state(self, value: tuple[float, float, float]) -> None:
        T_liquid_rel, m_liquid_rel, r_droplet_rel = value

        T_liq = T_liquid_rel * self.relative_factors[0]
        m_liq = m_liquid_rel * self.relative_factors[1]
        r_droplet_m = r_droplet_rel * self.relative_factors[2]

        # Note that when an error is raised here, the simulation does NOT stop automatically
        # Rather, the solver interprets this as a wrong input/too large step/etc. and acts accordingly
        # Liquid temperature can never be negative (in fact it should never even get close to this)
        if T_liq <= 0.0:
            err_msg = self._err_msg(f"Liquid temperature must be positive. Currently: {T_liq} K")
            raise SprayReactorNegativeError(err_msg, spray_obj=self, consider_convert=False)

        # very small (absolute) values are considered zero to avoid numerical issues
        # this also prevents slightly negative values from breaking the simulation
        if abs(m_liq) <= self._mliq_cutoff:
            m_liquid_rel = 0.0
        if abs(r_droplet_m) <= self._radius_cutoff:
            r_droplet_rel = 0.0

        # Non-negligible negative values of m_liquid or r_droplet are not allowed, as they are non-physical
        if not self._permissive_neg and (m_liq < -self._neg_tol or r_droplet_m < -self._neg_tol):
            err_msg = self._err_msg(
                f"Liquid mass and droplet radius cannot be negative. Currently (m_l, r_d): ({m_liq}, {r_droplet_m})"
            )
            # raise from None to avoid lengthy tracebacks of recurring SprayReactorNegativeErrors
            raise SprayReactorNegativeError(err_msg, spray_obj=self, consider_convert=True) from None

        # Impossible to have a droplet with zero radius if the liquid mass is non-zero (within tolerance)
        if self._disallow_posmliq_zerord and m_liq > self._mliq_cutoff and r_droplet_rel <= 0.0:
            err_msg = self._err_msg(
                "Droplet radius cannot be zero if liquid mass is positive. "
                f"Currently (m_l, r_d): ({m_liq}, {r_droplet_m})"
            )
            # raise from None to avoid lengthy tracebacks of recurring SprayReactorNegativeErrors
            raise SprayReactorNegativeError(err_msg, spray_obj=self, consider_convert=True) from None

        # only if there was no error, update the values
        self._state = (T_liquid_rel, m_liquid_rel, r_droplet_rel)

    # _state serves as a cache key
    @override
    @cache_keepsignature
    def _get_T_liq(self, _state: tuple[float, float, float]) -> float:
        return _state[0] * self.relative_factors[0]

    @override
    @cache_keepsignature
    def _get_m_liq(self, _state: tuple[float, float, float]) -> float:
        return _state[1] * self.relative_factors[1]

    @override
    @cache_keepsignature
    def _get_r_droplet(self, _state: tuple[float, float, float]) -> float:
        return _state[2] * self.relative_factors[2]

    @override
    @cache_keepsignature
    def _get_N_droplets(self, _state: tuple[float, float, float]) -> float:
        return self.m_liquid / self.m_droplet if self.m_droplet != 0 else 0  # number of droplets

    @override
    def Tmr(self) -> tuple[float, float, float]:
        """Current state of the spray in SI units (T_liquid, m_liquid, r_droplet)."""
        return self.state_SI()  # for this subclass, Tmr = state_SI, and state_SI func faster than default Tmr func


class SprayReactorMass(SprayReactorBase):
    """
    Spray reactor using mass-based state variables (T_liquid, m_liquid, r_droplet).
    """

    spray_bin_class: ClassVar[type[SprayPropertiesBase]] = SprayPropertiesMass
    type: ClassVar = "SprayReactorMass"  # this needs to go below so type is not redefined (blame Cantera name)

    _4thirdspi: Final = 4 / 3 * math.pi  # we call this a lot so worth it

    @override
    @profile_keepsignature
    def _liq_phase_equations_per_bin(
        self,
        spray_obj: SprayPropertiesBase,  # likely SprayPropertiesMass, but could be any SprayPropertiesBase
        LHS: MutSeqOrMemView[float],
        RHS: MutSeqOrMemView[float],
        *,
        Tg: float,
        Pg: float,
        Yg: Float1DArr,
        mliq_tot: float,
    ) -> tuple[float, float, float]:
        # LIQUID PHASE STATE VARIABLES
        T_liquid, m_liquid, r_droplet = spray_obj.state_SI()  # in SI units (K, kg, m)

        # IN AND OUT FLOWS
        mflow_out_tot = sum(
            o.mf_liq(spray_obj.idx, up_mliq_bin=m_liquid, up_mliq_tot=mliq_tot) for o in self.spray_outlets
        )
        # these terms are used in equations below, quickest to have a single for loop for all
        T_inlet_sum_term, mflow_in_tot, m_inlet_sum_term = 0.0, 0.0, 0.0
        for T_i, mflow_i, r_i, cp_l_i, rho_l_i in self._liq_inlet_flows(spray_obj.idx):
            T_inlet_sum_term += mflow_i * cp_l_i * (T_i - T_liquid)
            mflow_in_tot += mflow_i
            # no need to check for rho_in/r_in > 0 as _liq_inlet_flows already eliminates invalid ones
            m_inlet_sum_term += mflow_i / rho_l_i * (1 - r_droplet / r_i)

        LHS[0], LHS[1], LHS[2] = 1.0, 1.0, 1.0  # LHS = 1 in most cases, if not will be overwritten below

        if mflow_in_tot <= 0.0 and (m_liquid <= 0.0 or r_droplet <= 0.0):
            # no liquid in the reactor and no liquid coming in => no evaporation, no energy transfer
            # in order to be solveable with solve_steady, cannot have RHS = 0 always (otherwise singular)
            # so set to go towards target value (0 for rd/ml, T_liquid_init for T_liquid)
            # ideally this should only trigger for evalSteady (called for solve_steady, not for advance_to_steady)
            # but not possible to distinguish between evalSteady and eval, so we just always do it
            RHS[0] = spray_obj.Tl_init - T_liquid  # towards Tl_init -> valid reagrdless of whether energy is enabled
            RHS[1] = -m_liquid  # towards 0
            RHS[2] = -r_droplet  # towards 0
            return 0.0, 0.0, T_liquid

        rho_l = spray_obj.rho_l

        # faster than spray_obj.N_droplets as it avoids recalculating m_liq and r_droplet
        N_droplets = m_liquid / (self._4thirdspi * r_droplet**3 * rho_l) if r_droplet > 0.0 else 0.0
        mdot_evap_d, mdot_evap_tot, Qdot_in_tot = self._evap_lefebvre(
            spray_obj, Tg=Tg, Pg=Pg, Yg=Yg, Tl=T_liquid, rd=r_droplet, Nd=N_droplets
        )

        # Equation setup: LHS[i] * dy[i]/dt = RHS[i]
        # Assumption: Le=1, Re=0

        # mliquid cpl dT/dt = Qdot_in_tot - mdot_evap_tot * L_vap + sum(m_liq_in * cp_liq * (T_liq_in - T_liq))
        if self.energy_enabled:
            if m_liquid > 0.0:
                LHS[0] = m_liquid * spray_obj.cp_l
                RHS[0] = Qdot_in_tot - mdot_evap_tot * spray_obj.Lv + T_inlet_sum_term
            else:  # no spray currently in reactor, try to 'jump' to inlet value for temperature
                RHS[0] = T_inlet_sum_term * 100.0  # go up for Tin>T_l, down for Tin<T_l, const for Tin=T_l or ml_in=0
        else:
            # if energy is not enabled, then the liquid temperature should be constant
            # ideally this should only trigger for evalSteady (called for solve_steady, not for advance_to_steady)
            # but not possible to distinguish between evalSteady and eval, so we just always do it
            # advance_to_steady should in any case not move far from Tl_init and this will stabilise it towards it
            RHS[0] = spray_obj.Tl_init - T_liquid  # move towards initial value

        # dmliquid/dt = -mdot_evap_tot + sum(mliq_in) - sum(mliq_out)
        RHS[1] = -mdot_evap_tot + mflow_in_tot - mflow_out_tot

        # dr/dt = -mdot_evap_d / (4*pi*r^2 * rho_l)  + r*rho_/mliquid * sum(mliq_in/rho_l_in * (1 - r/r_in))
        if m_liquid > 0.0 and r_droplet > 0.0:
            m_inlet_term = r_droplet * rho_l / m_liquid * m_inlet_sum_term
            RHS[2] = -mdot_evap_d / (4 * math.pi * r_droplet**2 * rho_l) + m_inlet_term
        else:
            # no spray currently in reactor => try to move towards inlet value for radius
            # this way it goes up for r_in>r_d, down for r_in<r_d, and stays the same for r_in=r_d or ml_in=0
            RHS[2] = m_inlet_sum_term * 100.0

        return mdot_evap_tot, Qdot_in_tot, T_liquid
