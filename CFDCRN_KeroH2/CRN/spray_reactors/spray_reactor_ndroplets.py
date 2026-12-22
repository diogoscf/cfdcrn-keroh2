from __future__ import annotations

import math
from typing import ClassVar, override  # need override at runtime

from CFDCRN_KeroH2.CRN.spray_reactors.spray_reactor_base import (
    SprayPropertiesBase,
    SprayReactorBase,
    SprayReactorNegativeError,
)
from CFDCRN_KeroH2.util import cache_keepsignature, config

TYPE_CHECKING = False
if TYPE_CHECKING:
    from CFDCRN_KeroH2.util.types import Float1DArr, MutSeqOrMemView


class SprayPropertiesNDroplets(SprayPropertiesBase):
    """
    Class representing the properties of the spray in a reactor

    Attributes
    ----------
    T_liquid_rel : float
        Droplet temperature as a fraction of T_max
    N_d_rel : float
        Number of droplets as a fraction of Nd_max
    r_droplet_mm : float
        Droplet radius (mm)
    T_max : float (default config.T_MAX)
        Maximum possible temperature of the reactor.
        Used to store T_liquid as a fraction to deal with bounds.
    """

    var_names = ("T_liquid_rel", "N_d_rel", "r_droplet_mm")
    _nd_cutoff: float  # cutoff for number of droplets, below which it is considered zero

    @override
    def set_state_from_Tmr(self, Tl_init: float, ml_init: float, rd_init: float) -> None:
        V_droplet = 4 / 3 * math.pi * (rd_init**3)
        Nd_init = ml_init / (V_droplet * self.fuel_props.rho_liq(Tl_init)) if ml_init > 0.0 else 0.0

        self.Tl_init = Tl_init

        # store state as fractions to deal with bounds and small numbers
        T_liquid_rel = Tl_init / self.relative_factors[0]
        N_d_rel = Nd_init / self.relative_factors[1]
        r_droplet_rel = rd_init / self.relative_factors[2]

        self._state = (T_liquid_rel, N_d_rel, r_droplet_rel)

        # this is called at init => if nd_cutoff is not set, set it to the default value from config
        if not hasattr(self, "_nd_cutoff"):
            self._nd_cutoff = config.SPRAY_REACTOR_ND_CUTOFF

    @override
    def _get_default_relative_factors(self) -> tuple[float, float, float]:
        return config.T_MAX, config.ND_MAX, self._r_droplet_conv

    @override
    def _set_state(self, value: tuple[float, float, float]) -> None:
        T_liquid_rel, N_d_rel, r_droplet_rel = value

        # extremely permissive of negative values:
        if config.SPRAY_REACTOR_PERMISSIVENEG:
            N_d_rel = max(N_d_rel, 0.0)  # number of droplets cannot be negative
            r_droplet_rel = max(r_droplet_rel, 0.0)  # droplet radius cannot be negative

        T_liq = T_liquid_rel * self.relative_factors[0]
        N_d = N_d_rel * self.relative_factors[1]
        r_droplet = r_droplet_rel * self.relative_factors[2]

        # very small (absolute) values are considered zero to avoid numerical issues
        # this also prevents slightly negative values from breaking the simulation
        if abs(N_d) <= self._nd_cutoff:
            N_d_rel = 0.0
        if abs(r_droplet) <= self._radius_cutoff:
            r_droplet_rel = 0.0

        # Note that when an error is raised here, the simulation does NOT stop automatically
        # Rather, the solver interprets this as a wrong input/too large step/etc. and acts accordingly
        # Liquid temperature can never be negative (in fact it should never even get close to this)
        if T_liq <= 0.0:
            err_msg = self._err_msg(f"Liquid temperature must be positive. Currently: {T_liq} K")
            raise SprayReactorNegativeError(err_msg, spray_obj=self, consider_convert=False)

        # Non-negligible negative values of N_d or r_droplet are not allowed, as they are non-physical
        if N_d_rel < -self._neg_tol or r_droplet_rel < -self._neg_tol:
            err_msg = self._err_msg(
                f"Number of droplets and droplet radius cannot be negative. Currently (N_d, r_d): ({N_d}, {r_droplet})"
            )
            # raise from None to avoid lengthy tracebacks of recurring SprayReactorNegativeErrors
            raise SprayReactorNegativeError(err_msg, spray_obj=self, consider_convert=True) from None

        # only if there was no error, update the values
        self._state = (T_liquid_rel, N_d_rel, r_droplet_rel)

    # _state serves as a cache key
    @override
    @cache_keepsignature
    def _get_m_liq(self, _state: tuple[float, float, float]) -> float:
        return self.N_droplets * self.m_droplet

    @override
    @cache_keepsignature
    def _get_T_liq(self, _state: tuple[float, float, float]) -> float:
        return _state[0] * self.relative_factors[0]

    @override
    @cache_keepsignature
    def _get_N_droplets(self, _state: tuple[float, float, float]) -> float:
        return _state[1] * self.relative_factors[1]

    @override
    @cache_keepsignature
    def _get_r_droplet(self, _state: tuple[float, float, float]) -> float:
        return _state[2] * self.relative_factors[2]


class SprayReactorNDroplets(SprayReactorBase):
    """
    Spray reactor
    """

    spray_bin_class: ClassVar[type[SprayPropertiesBase]] = SprayPropertiesNDroplets
    type: ClassVar = "SprayReactorNDroplets"  # this needs to go below so type is not redefined (blame Cantera name)

    @override
    def _liq_phase_equations_per_bin(
        self,
        spray_obj: SprayPropertiesBase,  # likely SprayPropertiesNDroplets, but could be any SprayPropertiesBase
        LHS: MutSeqOrMemView[float],
        RHS: MutSeqOrMemView[float],
        *,
        Tg: float,
        Pg: float,
        Yg: Float1DArr,
        mliq_tot: float,
    ) -> tuple[float, float, float]:
        # LIQUID PHASE STATE VARIABLES
        T_liquid, N_droplets, r_droplet = spray_obj.state_SI()  # in SI units (K, [-], m)
        m_liquid = spray_obj.m_liquid

        # IN AND OUT FLOWS
        mflow_out_tot = sum(
            o.mf_liq(spray_obj.idx, up_mliq_bin=m_liquid, up_mliq_tot=mliq_tot) for o in self.spray_outlets
        )
        # these terms are used in equations below, quickest to have a single for loop for all
        T_inlet_sum_term, mflow_in_tot, min_over_rhoin_sum, min_over_rhoin_rin_sum = 0.0, 0.0, 0.0, 0.0
        for T_i, mflow_i, r_i, cp_l_i, rho_l_i in self._liq_inlet_flows(spray_obj.idx):
            T_inlet_sum_term += mflow_i * cp_l_i * (T_i - T_liquid)
            mflow_in_tot += mflow_i
            # no need to check for rho_in/r_in > 0 as _liq_inlet_flows already eliminates invalid ones
            min_over_rhoin_i = mflow_i / rho_l_i
            min_over_rhoin_sum += min_over_rhoin_i
            min_over_rhoin_rin_sum += min_over_rhoin_i / r_i
        # short for: (mflow_liq_in / rho_l_in * (1 - r_droplet / r_in)).sum()
        m_inlet_sum_term = min_over_rhoin_sum - r_droplet * min_over_rhoin_rin_sum

        rho_l = spray_obj.rho_l

        mdot_evap_d, mdot_evap_tot, Qdot_in_tot = self._evap_lefebvre(
            spray_obj, Tg=Tg, Pg=Pg, Yg=Yg, Tl=T_liquid, rd=r_droplet, Nd=N_droplets
        )

        # Equation setup: LHS[i] * dy[i]/dt = RHS[i]
        # Assumption: Le=1, Re=0

        # TEMPERATURE EQUATION
        # mliquid cpl dT/dt = Qdot_in_tot - mdot_evap_tot * L_vap + sum(m_liq_in * cp_liq * (T_liq_in - Td))
        if self.energy_enabled:
            if m_liquid > self._mliq_cutoff:  # not 0.0 to avoid singularities
                LHS[0] = m_liquid * spray_obj.cp_l
                RHS[0] = Qdot_in_tot - mdot_evap_tot * spray_obj.Lv + T_inlet_sum_term
            else:
                # no spray currently in reactor, try to move towards inlet value for temperature
                # small change to avoid numerical issues
                #       => the hope is that m_liq will become non-zero and that will drive the equation
                LHS[0] = 1.0
                # this way it goes up for T_in>T_l, down for T_in<T_l, and stays the same for T_in=T_l or ml_in=0
                RHS[0] = T_inlet_sum_term / 1000.0
        else:
            # if energy is not enabled, then the liquid temperature should be constant
            # ideally this should only trigger for evalSteady (called for solve_steady, not for advance_to_steady)
            # but not possible to distinguish between evalSteady and eval, so we just always do it
            # advance_to_steady should in any case not move far from Tl_init and this will stabilise it towards it
            LHS[0] = 1.0
            RHS[0] = spray_obj.Tl_init - T_liquid  # move towards initial value

        # NUMBER OF DROPLETS EQUATION
        # 4/3 π r^3 d(Nd)/dt = sum(mliq_in) - sum(liq_out) - 3 rho_l sum(mliq_in/rho_l_in * (1 - r/r_in))
        if r_droplet > 0.0 and N_droplets > 0.0:
            LHS[1] = (4.0 / 3.0) * math.pi * r_droplet**3 * N_droplets
            RHS[1] = mflow_in_tot - mflow_out_tot - 3 * rho_l * m_inlet_sum_term
        else:
            # no spray currently in reactor => d(Nd)/dt = m_in_tot/m_d_in_avg
            # working it out, (4/3 π) dNd/dt = sum(ml_in/(r_in*rho_in))^3/sum(mlin/rho_in)^2
            LHS[1] = (4.0 / 3.0) * math.pi

            RHS_term = min_over_rhoin_rin_sum**3 / min_over_rhoin_sum**2 if min_over_rhoin_sum > 0.0 else 0.0
            if r_droplet > 0.0:
                RHS_term -= mflow_out_tot / spray_obj.m_droplet
            if N_droplets <= 0.0 and RHS_term < 0.0:
                RHS_term = 0.0  # if there are no droplets, the number of droplets cannot decrease
            RHS[1] = RHS_term

        # DROPLET RADIUS EQUATION
        # dr/dt = -mdot_evap_d / (4*pi*r^2 * rho_l)  + r*rho_/mliquid * sum(mliq_in/rho_l_in * (1 - r/r_in))
        # => 4 π r^2 dr/dt = -mdot_evap_d / rho_l + 3/Nd * sum(mliq_in/rho_l_in * (1 - r/r_in))
        if N_droplets > 0.0 and r_droplet > 0.0:
            LHS[2] = 4.0 * math.pi * r_droplet**2
            RHS[2] = -mdot_evap_d / rho_l + (3 / N_droplets * m_inlet_sum_term)
        else:
            # no spray currently in reactor => try to move towards inlet value for radius
            # small change to avoid numerical issues
            # => Nd and r_d should become non-zero and that will drive the equation
            LHS[2] = 1.0
            # this way it goes up for r_in>r_d, down for r_in<r_d, and stays the same for r_in=r_d or ml_in=0
            RHS[2] = m_inlet_sum_term / 1000

        return mdot_evap_tot, Qdot_in_tot, T_liquid
