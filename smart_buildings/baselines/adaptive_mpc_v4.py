"""Per-zone adaptive HVAC controller v4 with occupancy observer and inverse load balancing."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numba import njit
from scipy import ndimage


# ---------------------------------------------------------------------------
# Tariff and carbon schedules
# ---------------------------------------------------------------------------
WEEKDAY_PRICE = np.array([
    16., 16., 16., 16., 16., 16.,
    18., 18., 18., 18., 18., 18.,
    20., 20., 20., 20., 20., 20., 20.,
    16., 16., 16., 16., 16.,
], dtype=np.float64)
WEEKEND_PRICE = np.full(24, 16., dtype=np.float64)
CARBON_BY_HOUR = np.array([
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
], dtype=np.float64)
GAS_PRICE_J = 7.7 / (293.07107 * 3.6e6)
GAS_CARBON_J = 53.12 / (293.07107 * 3.6e6)


# ---------------------------------------------------------------------------
# Configuration and ablation variants
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Configuration flags and physical tuning parameters for AdaptiveMPCV4Policy."""
    heat_margin: float = 0.283
    cool_margin: float = 0.260
    recovery_qp: bool = False
    storage_vent: bool = False
    conservative_exits: bool = False
    recovery_reserve: bool = False
    balance_forecast: bool = False
    measured_margins: bool = False
    inverse_trim: bool = False
    transient_guard: bool = False
    cooling_observer: bool = False
    cooling_ramp: bool = False
    load_matching: bool = False
    inverse_start: bool = False
    capacity_prior: bool = False
    deep_setback: bool = False
    reconcile_heat: bool = False
    room_setback: float = 0.
    allocate_terminals: bool = False
    sequence_mpc: bool = False
    trajectory_cost: bool = False
    tau_bias: float = 7.28
    capacity_fraction: float = 0.752
    schedule_edges: bool = True
    dense_supply: bool = True
    coupled: bool = True
    adaptive_margin: bool = True
    economic_dispatch: bool = True

    adaptive_hws: bool = False
    hws_mode: int = 1
    exact_physics: bool = False
    multi_economic: bool = False
    pressure_capping: bool = False
    w_comf: float = 2.0
    margin_scale: float = 1.0
    eod_coast: bool = False
    precool_guard: bool = False
    max_heat_lead: int = 192
    preheat_p_cap: float = 2000.0
    ext_aware: bool = False
    tou_precool: bool = False
    robust_guards: bool = True

    def __post_init__(self):
        if self.cooling_observer and not (self.inverse_trim and self.conservative_exits and self.deep_setback):
            raise ValueError("Cooling observer requires inverse control and conservative room detection")
        if (self.inverse_start or self.inverse_trim) and not (self.reconcile_heat and self.room_setback):
            raise ValueError("Inverse control requires the room observer with heat reconciliation")
        if self.measured_margins and not (self.balance_forecast and self.trajectory_cost and self.sequence_mpc):
            raise ValueError("Measured margins require fused forecasts and sequence MPC with trajectory costs")
        if self.deep_setback and not (self.room_setback and self.conservative_exits):
            raise ValueError("Deep setback requires conservative departure detection")
        if self.balance_forecast and not self.room_setback:
            raise ValueError("Balance forecast requires the room observer")
        if self.economic_dispatch and not self.coupled:
            raise ValueError("Economic dispatch requires the coupled horizon forecast")


# Physical air and water heat-capacity constants in SI/kW units.
# Temperatures are in K, and zone thermal power is in kW.
AIR = 1.2 * 1006.
WATER = 1000. * 4180. * 0.108 / 3600.
WATER_MAX = WATER * math.sqrt(20.)
DISCHARGE_MAX = 308.15


VARIANTS = {
    "base": Settings(
        schedule_edges=False, dense_supply=False, coupled=False,
        adaptive_margin=False, economic_dispatch=False,
    ),
    "economic": Settings(),
    "v2_economic": Settings(
        adaptive_hws=True,
        hws_mode=1,
        exact_physics=True,
        multi_economic=True,
        pressure_capping=True,
        w_comf=2.0,
        margin_scale=1.0,
        precool_guard=True,
        eod_coast=True,
        robust_guards=True,
    ),
}

VARIANTS["trajectory"] = replace(VARIANTS["v2_economic"], trajectory_cost=True)
VARIANTS["sequence"] = replace(VARIANTS["trajectory"], sequence_mpc=True)
VARIANTS["v3_air_mpc"] = replace(
    VARIANTS["sequence"], recovery_qp=True, storage_vent=True, allocate_terminals=True
)
VARIANTS["v4_initial"] = replace(VARIANTS["v3_air_mpc"], room_setback=4.)
VARIANTS["v4_thermal"] = replace(
    VARIANTS["v4_initial"],
    recovery_reserve=True,
    conservative_exits=True,
    reconcile_heat=True,
    balance_forecast=True,
)
VARIANTS["v4_margins"] = replace(
    VARIANTS["v4_thermal"],
    measured_margins=True,
    capacity_prior=True,
    deep_setback=True,
)
VARIANTS["v4_inverse"] = replace(
    VARIANTS["v4_margins"],
    transient_guard=True,
    inverse_start=True,
    inverse_trim=True,
)
VARIANTS["v4_previous"] = replace(
    VARIANTS["v4_inverse"],
    load_matching=True,
    cooling_ramp=True,
)
VARIANTS["v4_adaptive_mpc"] = replace(
    VARIANTS["v4_previous"],
    cooling_observer=True,
)

V4_ADAPTIVE_MPC_SETTINGS = VARIANTS["v4_adaptive_mpc"]


# ---------------------------------------------------------------------------
# Numba physics and optimization kernels
# ---------------------------------------------------------------------------
@njit
def forecast(theta, air, slab, outdoor, schedule, steps, heat, delay):
    """Forecast zone air temperatures over fixed outdoor temperature and heat inputs."""
    air = air.copy()
    slab = slab.copy()
    for t in range(steps):
        mean = np.mean(air)
        for z in range(len(air)):
            a, b, c, d, e, f = theta[z]
            x = air[z]
            air[z] = x + a * (outdoor - x) + c * (slab[z] - x) + d * (mean - x) + e * schedule + f
            if t >= delay:
                air[z] += b * heat[z]
            slab[z] += (air[z] - slab[z]) / 24.
    return air


@njit
def plant_choice_orig(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo):
    """Select supply-air temperature, static pressure, and recirculation fraction for one AHU."""
    ret = np.mean(x)
    best = np.inf
    best_values = np.zeros((4, len(x)))
    best_plant = (305., 200., 0.7)
    for sat in setpoints:
        recirc = 0.7
        if outside < ret - 1. and np.min(upper) < 0.:
            recirc = min(0.7, max(0., (sat - outside) / (ret - outside)))
        mix = recirc * ret + (1. - recirc) * outside
        supply = min(sat, mix)
        kink = WATER_MAX * max(0., water - supply) / max(DISCHARGE_MAX - supply, 0.5)
        want = np.zeros(len(x))
        for z in range(len(x)):
            if upper[z] < 0 and x[z] > supply + 0.2:
                want[z] = min(full[z], -1000. * upper[z] / (x[z] - supply))
            elif lower[z] > 0:
                want[z] = min(full[z], 1000. * lower[z] / max(DISCHARGE_MAX - x[z], 0.5), kink)
        pressure = max(200., min(2000., 2000. * np.max(want / full) ** 2))
        available = full * np.sqrt(pressure / 2000.)
        damper = np.minimum(1., np.maximum(0.1, want / available))
        flow = available * damper
        requested = np.minimum(DISCHARGE_MAX, x + 1000. * lower / flow)
        if cold_bleed:
            for z in range(len(x)):
                if damper[z] <= 0.100001:
                    requested[z] = max(requested[z], band_lo + 0.5)
        water_flow = np.minimum(WATER_MAX, flow * np.clip((requested - supply) / max(0.01, water - supply), 0., 1.))
        discharge = supply + np.minimum(1., water_flow / flow) * (water - supply)
        reheat = np.maximum(0., flow * (discharge - supply))
        delivered = flow * (discharge - x) / 1000.
        volume = np.sum(flow) / AIR
        cost = 2. * volume * (pressure * (2. - recirc) / 0.9 + AIR * max(0., mix - supply) / 3.5)
        cost += np.sum(reheat) + 1e6 * np.sum(np.maximum(0., delivered - upper))
        if cost < best:
            best = cost
            best_plant = (sat, pressure, recirc)
            best_values[0] = damper
            best_values[1] = water_flow
            best_values[2] = flow
            best_values[3] = discharge
    return best_plant, best_values


@njit
def plant_choice_v2(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo,
                    c_e, c_g, p_cap, is_ext):
    """Select AHU setpoints while accounting for pump power and fan static pressure cap."""
    ret_mean = np.mean(x)
    best = np.inf
    best_values = np.zeros((4, len(x)))
    best_plant = (305., 200., 0.7)
    has_cool = np.min(upper) < 0.
    for sat in setpoints:
        recirc_list = np.array([0.7, 0.7])
        n_rec = 1
        if outside < ret_mean - 0.5 and has_cool:
            eco = min(0.7, max(0., (sat - outside) / max(ret_mean - outside, 1e-6)))
            if abs(eco - 0.7) > 0.02:
                recirc_list[1] = eco
                n_rec = 2
        for ri in range(n_rec):
            recirc = recirc_list[ri]
            ret = ret_mean
            # Recompute flow-weighted return temperature after solving terminal dampers.
            for _ in range(2):
                mix = recirc * ret + (1. - recirc) * outside
                supply = min(sat, mix)
                kink = WATER_MAX * max(0., water - supply) / max(DISCHARGE_MAX - supply, 0.5)
                want = np.zeros(len(x))
                for z in range(len(x)):
                    if upper[z] < 0. and x[z] > supply + 0.2:
                        want[z] = min(full[z], -1000. * upper[z] / (x[z] - supply))
                    elif lower[z] > 0.:
                        want[z] = min(full[z], 1000. * lower[z] / max(DISCHARGE_MAX - x[z], 0.5), kink)
                pressure = max(200., min(p_cap, 2000. * np.max(want / full) ** 2))
                available = full * np.sqrt(pressure / 2000.)
                damper = np.minimum(1., np.maximum(0.1, want / available))
                flow = available * damper
                fsum = np.sum(flow)
                if fsum > 1e-9:
                    ret = np.sum(flow * x) / fsum
            mix = recirc * ret + (1. - recirc) * outside
            supply = min(sat, mix)
            requested = np.minimum(DISCHARGE_MAX, x + 1000. * lower / flow)
            if cold_bleed:
                for z in range(len(x)):
                    if damper[z] <= 0.100001 and is_ext[z]:
                        requested[z] = max(requested[z], band_lo + 0.5)
            water_flow = np.minimum(WATER_MAX, flow * np.clip((requested - supply) / max(0.01, water - supply), 0., 1.))
            discharge = supply + np.minimum(1., water_flow / flow) * (water - supply)
            reheat = np.maximum(0., flow * (discharge - supply))
            delivered = flow * (discharge - x) / 1000.
            volume = np.sum(flow) / AIR
            fan_w = volume * pressure * (2. - recirc) / 0.9
            chiller_w = volume * AIR * max(0., mix - supply) / 3.5
            max_wf = np.max(water_flow)
            pump_w = 0.
            if max_wf > 0.:
                head_bar = min(20., max(0.02, (max_wf / WATER) ** 2))
                pump_w = (np.sum(water_flow) / 4.18e6) * (head_bar * 1e5 / 0.98)
            reheat_w = np.sum(reheat)
            viol = np.sum(np.maximum(0., delivered - upper)) + np.sum(np.maximum(0., lower - delivered))
            cost = c_e * (fan_w + chiller_w + pump_w) + c_g * reheat_w + 1e3 * viol
            if cost < best:
                best = cost
                best_plant = (sat, pressure, recirc)
                best_values[0] = damper
                best_values[1] = water_flow
                best_values[2] = flow
                best_values[3] = discharge
    return best_plant, best_values


@njit
def choose_sequence(x, slab, theta, bias, outdoor, building_mean, building_rooms,
                    scheduled, lo, hi, flow, outlet, energy, comfort_weight):
    """Select the first action in a 3-stage receding-horizon sequence using branch and bound."""
    n_actions, n_rooms = flow.shape

    def advance(room, mass, action, steps, cost, weight, bound):
        for _ in range(steps):
            delta = 0.
            for z in range(n_rooms):
                delta += room[z] - x[z]
            mean = building_mean + delta / building_rooms
            discomfort = 0.
            for z in range(n_rooms):
                a, b, c, d, e, f = theta[z]
                current = room[z]
                heat = flow[action, z] * (outlet[action, z] - current) / 1000.
                room[z] += (a * (outdoor - current) + b * heat + c * (mass[z] - current)
                            + d * (mean - current) + e * scheduled + f + bias[z])
                mass[z] += (room[z] - mass[z]) / 24.
                gap = max(0., lo[z] - room[z], room[z] - hi[z])
                discomfort += gap / 5. if gap <= 5. else 1. + ((gap - 5.) / 5.) ** 2
            cost += weight * (energy[action] + comfort_weight * discomfort)
            weight *= .93
            if cost >= bound:
                break
        return cost, weight

    best_cost = np.inf
    best_first = 0
    # Copy stage states separately before exploring downstream action branches.
    air1, mass1 = np.empty_like(x), np.empty_like(slab)
    air2, mass2 = np.empty_like(x), np.empty_like(slab)
    air3, mass3 = np.empty_like(x), np.empty_like(slab)
    for first in range(n_actions):
        air1[:] = x
        mass1[:] = slab
        cost1, weight1 = advance(air1, mass1, first, 1, 0., 1., best_cost)
        if cost1 >= best_cost:
            continue
        for middle in range(n_actions):
            air2[:] = air1
            mass2[:] = mass1
            cost2, weight2 = advance(air2, mass2, middle, 2, cost1, weight1, best_cost)
            if cost2 >= best_cost:
                continue
            for last in range(n_actions):
                air3[:] = air2
                mass3[:] = mass2
                cost, _ = advance(air3, mass3, last, 3, cost2, weight2, best_cost)
                if cost < best_cost:
                    best_first, best_cost = first, cost
    return best_first


@njit
def allocate_rooms(x, full, baseline, gain, lo, hi, supply, mixed, water,
                   pressure, recirc, c_e, c_g, w_comfort):
    """Allocate per-zone damper airflow and reheat water flow for fixed AHU settings."""
    h, rooms = baseline.shape
    values = np.zeros((4, rooms))
    total_cost = 0.
    max_head = 0.
    sum_wf = 0.
    air_price = c_e * (pressure * (2. - recirc) / (.9 * AIR) + (mixed - supply) / 3.5)
    lift = max(0., water - supply)
    discharge_limit = max(supply, min(water, DISCHARGE_MAX))
    for z in range(rooms):
        cap = full[z] * math.sqrt(pressure / 2000.)
        floor = 0.1 * cap
        passive = supply - x[z]
        hot = discharge_limit - x[z]
        best = np.inf
        # Evaluate boundary-hitting thermal powers plus passive airflow extremes.
        for k in range(2 * h + 3):
            if k < 2 * h:
                step = k // 2
                bound = lo[z] if k % 2 == 0 else hi[z]
                q = 1000. * (bound - baseline[step, z]) / gain[step, z]
            elif k == 2 * h:
                q = 0.
            elif k == 2 * h + 1:
                q = floor * passive
            else:
                q = cap * passive
            first_flow = -1.
            for source in range(2):
                slope = hot if source == 0 else passive
                flow = floor
                if abs(slope) > .01 and q / slope > floor:
                    flow = min(cap, q / slope)
                if source == 0 and passive < 0. and discharge_limit > supply:
                    kink = WATER_MAX * lift / (discharge_limit - supply)
                    flow = max(floor, min(flow, kink))
                # Skip duplicate candidate airflows produced by damper saturation.
                if flow == first_flow:
                    continue
                first_flow = flow
                coil = max(0., min(q - flow * passive, WATER_MAX * lift, flow * (discharge_limit - supply)))
                power = (flow * passive + coil) / 1000.
                cost = air_price * flow + c_g * coil
                if cost >= best:
                    continue
                for t in range(h):
                    y = baseline[t, z] + gain[t, z] * power
                    gap = max(0., lo[z] - y, y - hi[z])
                    cost += w_comfort / h * (gap / 5. if gap <= 5. else 1. + ((gap - 5.) / 5.) ** 2)
                    if cost >= best:
                        break
                if cost < best:
                    best = cost
                    values[0, z] = flow / cap
                    values[1, z] = coil / max(.001, lift)
                    values[2, z] = flow
                    values[3, z] = supply + coil / flow
        total_cost += best
        max_head = max(max_head, (values[1, z] / WATER) ** 2)
        sum_wf += values[1, z]
    total_cost += c_e * sum_wf / 4.18e6 * min(20., max(.02, max_head)) * 1.e5 / .98
    return total_cost, values


@njit
def economic_terminals(x, slab, theta, bias, outdoor, mean, full, lo, hi, water,
                       planned_pressure, planned_sat, planned_recirc, c_e, c_g, w_comfort):
    """Jointly optimize AHU supply settings and terminal allocations over a 4-step rollout."""
    rooms = len(x)
    h = 4
    free = np.empty((h, rooms))
    gain = np.empty((h, rooms))
    for z in range(rooms):
        base = x[z]
        mass = slab[z]
        response = 0.
        mass_response = 0.
        a, b, c, d, e, f = theta[z]
        for t in range(h):
            base += a * (outdoor - base) + c * (mass - base) + d * (mean - base) + e + f + bias[z]
            response += b - (a + c + d) * response + c * mass_response
            mass += (base - mass) / 24.
            mass_response += (response - mass_response) / 24.
            free[t, z], gain[t, z] = base, max(.0001, response)
    ret_mean = np.mean(x)
    max_return = np.max(x)
    best = np.inf
    choice = (planned_sat, planned_pressure, planned_recirc)
    best_values = np.zeros((4, rooms))
    pressures = (200., max(200., planned_pressure * .5), planned_pressure)
    for pi in range(3):
        pressure = pressures[pi]
        if pi > 0 and pressure == pressures[pi - 1]:
            continue
        for si, sat in enumerate((planned_sat, 305., 285.)):
            if si and sat == planned_sat:
                continue
            for ri, recirc in enumerate((planned_recirc, .7)):
                if ri and recirc == planned_recirc:
                    continue
                # Skip higher supply temperature candidates when the mixed air is already cooler.
                max_mix = recirc * max_return + (1. - recirc) * outdoor
                if si and max_mix + 1.e-8 < min(sat, planned_sat):
                    continue
                mixed = recirc * ret_mean + (1. - recirc) * outdoor
                _, v = allocate_rooms(x, full, free, gain, lo, hi, min(sat, mixed), mixed, water,
                                      pressure, recirc, c_e, c_g, w_comfort)
                mixed = recirc * np.dot(v[2], x) / v[2].sum() + (1. - recirc) * outdoor
                cost, v = allocate_rooms(x, full, free, gain, lo, hi, min(sat, mixed), mixed, water,
                                         pressure, recirc, c_e, c_g, w_comfort)
                if cost < best:
                    best = cost
                    choice = (sat, pressure, recirc)
                    best_values = v
    # Recompute discharge air temperature using final selected zone airflows.
    sat, pressure, recirc = choice
    supply = min(sat, recirc * np.dot(best_values[2], x) / best_values[2].sum() + (1. - recirc) * outdoor)
    for z in range(rooms):
        ratio = min(1., best_values[1, z] / best_values[2, z])
        reheat = max(0., min(DISCHARGE_MAX - supply, ratio * (water - supply)))
        best_values[3, z] = supply + reheat
    return choice, best_values


@njit
def chilled_air_reset(air, full, state, free, gain, lower, upper, outside, sat, pressure):
    """Optimize supply-air temperature and static pressure during pure mechanical cooling."""
    best = np.inf
    setting = sat
    best_pressure = pressure
    out = air.copy()
    candidate = np.empty_like(air)
    for k in range(-1, 48):
        trial = sat if k < 0 else 285. + .25 * k
        ratio = math.sqrt(.1)
        if k < 0:
            ratio = math.sqrt(pressure / 2000.)
        else:
            for j in range(len(air)):
                needed = max(0., free[j] - upper[j]) / gain[j]
                candidate[j] = needed / max(.05, upper[j] - trial)
                ratio = max(ratio, candidate[j] / full[j])
        if ratio > 1.000001:
            continue
        p = 2000. * ratio ** 2
        volume, current, returned, discomfort = 0., 0., 0., 0.
        for j in range(len(air)):
            f = air[j] if k < 0 else max(candidate[j], .1 * full[j] * ratio)
            candidate[j] = f
            predicted = (free[j] + gain[j] * f * trial) / (1. + gain[j] * f)
            volume += f
            current += f * state[j]
            returned += f * predicted
            discomfort += max(0., predicted - upper[j], lower[j] - predicted)
        # Free cooling cases are handled separately in ventilation_value.
        if .7 * current / volume + .3 * outside < trial or discomfort > 1.e-5:
            continue
        fan = volume / AIR * p * 1.3 / .9
        chiller = max(0., .7 * returned + volume * (.3 * outside - trial)) / 3.5
        if fan + chiller < best:
            best, setting, best_pressure = fan + chiller, trial, p
            out[:] = candidate
    return setting, best_pressure, out


@njit
def opening_cooling(x, slab, theta, bias, outside, upper, capacity, steps):
    """Compute first-step pre-cooling power so zones meet the upper band at occupancy start."""
    air = x.copy()
    mass = slab.copy()
    for t in range(steps):
        mean = air.mean()
        for z in range(len(x)):
            a, _, c, d, _, f = theta[z]
            air[z] += a * (outside - air[z]) + c * (mass[z] - air[z]) + d * (mean - air[z]) + f
            air[z] += bias[z] * .85 ** t
            mass[z] += (air[z] - mass[z]) / 24.

    upper_power = np.full(len(x), np.inf)
    weights = np.empty(steps)
    for z in range(len(x)):
        demand = air[z] - upper[z]
        available = .90 * capacity[z]
        if demand <= 0. or available < .0001:
            continue

        # Adjoint weights[t] measure Kelvin reduction at occupancy start per kW cooled at step t.
        a, b, c, d, _, _ = theta[z]
        air_adjoint, mass_adjoint = 1., 0.
        for t in range(steps - 1, -1, -1):
            joint = air_adjoint + mass_adjoint / 24.
            weights[t] = max(1.e-8, b * joint)
            air_adjoint, mass_adjoint = joint * (1. - a - c - d), joint * c + mass_adjoint * (23. / 24.)

        # Bisection solves for marginal cooling cost under quadratic peak demand weighting.
        peak_price = 1.25
        if demand >= available * weights.sum():
            first = available
        else:
            low, high = 0., (1. + peak_price) / weights.min()
            for _ in range(22):
                price = .5 * (low + high)
                delivered = 0.
                for t in range(steps):
                    fraction = min(1., max(0., (price * weights[t] - 1.) / peak_price))
                    delivered += weights[t] * available * fraction
                if delivered < demand:
                    low = price
                else:
                    high = price
            first = available * min(1., max(0., (high * weights[0] - 1.) / peak_price))
        if first > .01:
            upper_power[z] = -first
    return upper_power


@njit
def ventilation_value(x, mass, theta, bias, full, mean, weather, occupied, lo, hi, c_e, c_g):
    """Compare net operating cost of 15-minute outdoor night flush against keeping fans off."""
    dampers = np.zeros(len(x))
    total = 0.
    for z in range(len(x)):
        a, b, c, d, e, f = theta[z]
        costs = np.zeros(3)
        for j in range(3):
            air, slab = x[z], mass[z]
            fraction = 0. if j == 0 else (.1 if j == 1 else 1.)
            flow = full[z] * math.sqrt(.1) * fraction
            for t in range(len(weather)):
                outdoor = weather[t]
                y = air + a * (outdoor - air) + c * (slab - air) + d * (mean - air) + e * occupied[t] + f
                if t < 12:
                    y += bias[z] * .85 ** t
                if t < 3:
                    y += b * flow * (outdoor - air) / 1000.
                    costs[j] += c_e * flow / AIR * 200. * 2. / .9
                if occupied[t]:
                    # Account for downstream daytime heating or mechanical cooling offsets.
                    heat = max(0., lo[z] - y) / b
                    cool = max(0., y - hi[z]) / b
                    mix = .7 * air + .3 * outdoor
                    cold_lift = max(1., air - 285.)
                    bought_cold = c_e * (.30 + max(0., mix - 285.)) / (3.5 * cold_lift)
                    if outdoor < air - 1.:
                        bought_cold = min(bought_cold, c_e * 400. / (.9 * AIR * (air - outdoor)))
                    costs[j] += 1000. * (heat * c_g + cool * bought_cold)
                    y += b * (heat - cool)
                air = y
                slab += (air - slab) / 24.
        j = 2 if costs[2] < costs[1] else 1
        dampers[z] = 1. if j == 2 else .1
        total += costs[j] - costs[0]
    return total, dampers


# ---------------------------------------------------------------------------
# Occupancy and departure observers
# ---------------------------------------------------------------------------
def arrival_limits(rate, load, changes, area, seats):
    """Infer per-zone upper occupancy bounds from morning thermal load transients."""
    length, rooms = rate.shape
    fallback = np.full(rooms, seats, dtype=int)
    events = np.flatnonzero(changes > 0)
    if (seats not in (1, 2) or not len(events) or np.any(changes < 0)
            or changes.max() > rooms):
        return fallback, None

    # Four exponential decay bases model slow heat storage across room surfaces.
    memory = []
    for decay in (.12, .68, .90, .985):
        history = np.zeros_like(rate[1:])
        for i in range(1, length - 1):
            history[i] = decay * history[i - 1] + rate[i - 1]
        memory.append(history)
    features = [rate[1:], -rate[:-1]] + [-h for h in memory]
    design = np.stack(features, axis=-1).transpose(1, 0, 2)
    design *= area[:, None, None]
    design = np.concatenate((design, np.ones((rooms, length - 1, 1))), axis=2)
    target = np.diff(load, axis=0).T
    prior = np.array([23., 12.06, .18, .16, .12, .08, 0.])
    spread = np.array([3., .5, .3, .3, .3, .3, 10.])
    regularizer = np.diag((4. / spread) ** 2)
    transpose = design.transpose(0, 2, 1)
    try:
        projection = np.linalg.solve(transpose @ design + regularizer, transpose)
    except np.linalg.LinAlgError:
        return fallback, None
    residual = np.eye(length - 1) - design @ projection
    baseline = design @ prior - target
    signal = (residual @ baseline[:, :, None])[:, :, 0]

    # Restrict candidate arrival times to steps with positive occupancy increments.
    single = 70. ** 2 * residual[:, events, events] - 140. * signal[:, events]
    index = np.argmin(single, axis=1)
    row = np.arange(rooms)
    scores = [np.zeros(rooms), single[row, index]]
    containing = single.copy()
    if seats == 2:
        left, right = np.triu_indices(len(events))
        allowed = (left != right) | (changes[events[left]] >= 2)
        left, right = left[allowed], right[allowed]
        pair = single[:, left] + single[:, right]
        pair += 2. * 70. ** 2 * residual[:, events[left], events[right]]
        scores.append(np.min(pair, axis=1, initial=np.inf))
        np.minimum.at(containing.T, left, pair.T)
        np.minimum.at(containing.T, right, pair.T)

    costs = np.stack(scores, axis=1)
    fitted = costs.argmin(axis=1)
    best = costs.min(axis=1)
    # Require clear separation before tightening capacity bounds when occupants are unassigned.
    extra_cost = containing - best[:, None]
    rank = changes[events].astype(int) - 1
    allowance = np.sort(extra_cost, axis=0)[rank, np.arange(len(events))].max()
    more = np.arange(seats + 1)[None, :] > fitted[:, None]
    gap = np.min(np.where(more, costs, np.inf), axis=1) - best
    baseline[row, events[index]] -= 70. * (fitted == 1)
    error = (residual @ baseline[:, :, None])[:, :, 0]
    rms = np.sqrt(np.mean(error ** 2, axis=1))
    capacity = prior[0] - (projection[:, 0] * baseline).sum(axis=1)
    capacity = np.where((capacity > 15.) & (capacity < 36.), capacity, np.nan)
    # Large zones attenuate the 70 W single-occupant thermal step below noise level.
    resolvable = area * capacity * .025 < 70.
    trusted = ((gap > allowance + np.maximum(900., 36. * rms ** 2)) & resolvable
               & (area > 2.) & (rms < 6.) & (np.max(np.abs(error), axis=1) < 25.))
    return np.where(trusted, fitted, seats), capacity


class DepartureObserver:
    """Online RLS thermal-balance observer that identifies zone occupancy departures."""

    def __init__(self, cells, conservative_exits=False, transient_guard=False):
        self.transient_guard = transient_guard
        self.conservative_exits = conservative_exits
        self.exit_samples = []
        n = len(cells)
        # Initial zone heat capacity density is 23 W/K per square meter.
        self.air_scale = .04 * cells * 23.
        self.response = np.tile([1., .59, 0., 0.], (n, 1))
        self.cov = np.tile(np.diag(1. / np.square([600., 600., 1500., 1500.])), (n, 1, 1))
        self.drift = np.zeros(n)
        self.noise = np.full(n, 15.)
        self.signal = np.zeros((n, 4))
        self.last_heat = np.zeros(n)
        self.flow = np.zeros(n)
        self.outlet = np.zeros(n)
        self.drop = 0
        self.previous_count = 0
        self.peak = 0
        self.departures = np.zeros(n, dtype=np.int32)
        self.uncontested = np.zeros(n, dtype=np.int32)

    def observe(self, y, previous, flow, outlet, count, tick, opening, closing, step):
        """Update departure counts and thermal-balance RLS parameters from current measurements."""
        # Temperature change at step t aligns with action at t-2 and occupant count at t-1.
        heat = self.flow * (self.outlet - y)
        self.flow[:] = flow
        self.outlet[:] = outlet
        drop = self.drop
        self.drop = self.previous_count - count
        self.previous_count = count
        self.peak = max(self.peak, count)
        # Reset departure counters at shift boundaries or afternoon occupancy arrivals.
        if tick <= opening or tick >= closing or (tick >= 13 * 12 + 2 and self.drop < 0):
            self.departures.fill(0)
            self.uncontested.fill(0)
        if previous is None:
            return
        rate = self.air_scale * (y - previous)
        change = heat - self.last_heat
        self.last_heat = heat
        features = self.signal
        features[:, 0] = change
        if step >= 5 and tick not in (opening + 2, closing + 2):
            error = rate - np.sum(features * self.response, axis=1)
            watts = (error - self.drift) / np.clip(self.response[:, 0], .6, 1.25)
            if drop > 0 and self.drop >= 0 and max(13 * 12, opening) + 2 <= tick < closing:
                # Each departing occupant removes roughly 70 W of internal sensible heat.
                score = np.abs(watts + 70.) / 16. + np.maximum(0., self.noise - 8.) / 15.
                score += np.abs(change) / 4000.
                # Ignore zones undergoing large HVAC power transients.
                score[np.abs(change) > 350.] = np.inf
                score[self.air_scale <= 0.] = np.inf
                order = np.argsort(score)
                limit = 1.25
                if drop < len(order):
                    limit = min(limit, score[order[drop]] - .25)
                selected = order[:drop]
                selected = selected[score[selected] <= limit]
                if self.transient_guard:
                    # Also exclude zones whose previous step had a large power change.
                    selected = selected[np.abs(features[selected, 3]) <= 350.]
                if self.conservative_exits:
                    selected = self.confirm_exits(selected, watts, change, drop)
                self.departures[selected] += 1
            # Exclude unexplained jump outliers when updating the heat-balance RLS filter.
            learn = (np.abs(watts) < 35.) | (np.abs(change) > 500.)
            proj = np.einsum("nij,nj->ni", self.cov, features)
            gain = proj / (1. + np.sum(proj * features, axis=1))[:, None]
            self.response[learn] += (gain * error[:, None])[learn]
            self.cov[learn] -= (gain[:, :, None] * proj[:, None, :])[learn]
            self.drift += .35 * np.clip(error - self.drift, -30., 30.)
            self.noise += .1 * (np.minimum(np.abs(watts), 60.) - self.noise)
        else:
            self.drift.fill(0.)
        features[:, 2] = features[:, 1]
        features[:, 1] = rate
        features[:, 3] = change

    def confirm_exits(self, selected, watts, change, drop):
        """Filter ambiguous departures against the median residual signature of confirmed exits."""
        seats = max(1, math.ceil(self.peak / len(watts)))
        plausible = ((self.departures < seats) & (watts < -35.) & (watts > -175.)
                     & (np.abs(change) <= 350.) & (self.noise < 17.5))
        if np.count_nonzero(plausible) <= drop:
            self.uncontested[selected[plausible[selected]]] += 1
            self.exit_samples.extend(watts[selected])
            self.exit_samples = self.exit_samples[-128:]
            return selected
        if len(self.exit_samples) < 8:
            return selected[:0]

        # Median and MAD reject outliers caused by discrete fan speed steps.
        sample = np.asarray(self.exit_samples)
        center = np.median(sample)
        spread = 1.4826 * np.median(np.abs(sample - center))
        tolerance = np.clip(spread, 3., 10.)
        matches = np.abs(watts[selected] - center) <= tolerance
        return selected[matches & plausible[selected]]

    def one_step(self, y):
        """Predict one-step zone air temperature from the heat-balance model."""
        scale = np.maximum(1., self.air_scale)
        gain = np.clip(self.response[:, 0], .6, 1.25)
        net = self.flow * (self.outlet - y) - self.last_heat
        memory = np.sum(self.response[:, 1:] * self.signal[:, 1:], axis=1)
        rate = (memory + self.drift + gain * net) / (scale + gain * self.flow)
        return y + rate

    def inverse_load(self, y, tick, opening):
        """Compute predicted state, zero-flow baseline temperature, and thermal sensitivity."""
        scale = np.maximum(1., self.air_scale)
        alpha = np.clip(self.response[:, 0], .6, 1.25)
        power = self.last_heat
        memory = np.sum(self.response[:, 1:] * self.signal[:, 1:], axis=1)
        jump = self.air_scale * (8. / 23.)
        pending = self.flow * (self.outlet - y) - power
        change = pending + jump * (tick == opening + 1)
        rate = (memory + self.drift + alpha * change) / (scale + alpha * self.flow)
        x = y + rate
        delivered = self.flow * (self.outlet - x)
        memory = self.response[:, 1] * rate * scale + self.response[:, 2] * self.signal[:, 1]
        memory += self.response[:, 3] * (delivered - power)
        intrinsic = (memory + self.drift) / alpha + jump * (tick == opening) - delivered
        gain = alpha / scale
        return x, x + gain * intrinsic, gain

    def vacant(self):
        """Return a boolean mask of zones whose confirmed departures match estimated capacity."""
        n = len(self.departures)
        seats = max(1, math.ceil(self.peak / n))
        if self.peak < .7 * seats * n or seats > 2:
            return np.zeros(n, dtype=bool)
        return self.departures >= seats


# ---------------------------------------------------------------------------
# Receding-horizon controller
# ---------------------------------------------------------------------------
def _numeric_suffix(name: str) -> int:
    """Parse trailing integer suffix from an AHU or zone identifier."""
    return int(name.rsplit("_", 1)[1])


class ZonePolicy:
    """Receding-horizon adaptive MPC controller with per-zone RLS and departure observation."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config: Settings | None = None,
    ) -> None:
        m = building_meta_data
        self.cfg = config or V4_ADAPTIVE_MPC_SETTINGS
        self.lo, self.hi = map(float, m["comfort_temp_window"])
        self.open = round(12 * m["morning_start_hour"])
        self.close = round(12 * m["evening_start_hour"])
        self.index = {s: i for i, s in enumerate(m["observation_field_names"])}
        self.norm = m["observation_normalization_metadata"]
        self.n_cont = int(m["n_continuous_action"])
        self.n_disc = int(m["n_discrete_action"])
        ahus = sorted(m["ahu_zone_assignments"], key=_numeric_suffix)
        self.k = len(ahus)
        zones = []
        self.groups = []
        for ahu in ahus:
            start = len(zones)
            zones.extend(sorted((_numeric_suffix(s) for s in m["ahu_zone_assignments"][ahu]), key=int))
            self.groups.append(slice(start, len(zones)))
        self.n = len(zones)
        vavs = [f"VAV_{z}" for z in zones]
        idx = self.index
        self.t_idx = [idx[v + "_zone_air_temperature_sensor"] for v in vavs]
        self.f_idx = [idx[v + "_supply_air_flowrate_setpoint"] for v in vavs]
        self.o_idx = [idx[f"ahs_{a}_outside_air_temperature_sensor"] for a in ahus]
        self.o_names = [f"{a}_outside_air_temperature_sensor" for a in ahus]
        self.damper = [m["zone_action_indices"][v]["supply_air_damper_percentage_command"] for v in vavs]
        self.valve = [m["zone_action_indices"][v]["reheat_valve_percentage_command"] for v in vavs]
        self.sat = np.array(m["temp_indices"], dtype=int)
        self.press = np.array(m["pressure_indices"][:self.k], dtype=int)
        self.recirc = np.array(m["recirculation_indices"], dtype=int)
        self.hws = m["water_indices"][0]
        self.head = m["pressure_indices"][-1]
        self.hws_disc_idx = self.n_disc - 1
        if not self.cfg.robust_guards and (len(set(zones)) != self.n or self.n_disc != self.k + 1 or self.k != len(self.sat)):
            raise ValueError("Unexpected zone-to-AHU assignment or plant dimensions")
        action_names = [None] * self.n_cont
        for a, ahu in enumerate(ahus):
            action_names[self.sat[a]] = ahu + "_supply_air_temperature_setpoint"
            action_names[self.press[a]] = ahu + "_supply_air_static_pressure_setpoint"
            action_names[self.recirc[a]] = ahu + "_recirculation_percentage_command"
        action_names[self.hws] = "supply_water_temperature_setpoint"
        action_names[self.head] = "differential_pressure_setpoint"
        for d, v in zip(self.damper, self.valve):
            action_names[d] = "supply_air_damper_percentage_command"
            action_names[v] = "reheat_valve_percentage_command"
        native_min, native_max = np.zeros(self.n_cont), np.ones(self.n_cont)
        native_min[self.sat], native_max[self.sat] = 285., 305.
        native_max[self.press] = 2000.
        native_min[self.hws], native_max[self.hws] = 310., 350.
        native_max[self.head] = 20.
        for i, name in enumerate(action_names):
            bounds = m.get("action_normalization_metadata", {}).get(name)
            if bounds is not None:
                native_min[i], native_max[i] = bounds["min_native_value"], bounds["max_native_value"]
        self.min_action, self.action_span = native_min, np.maximum(1e-9, native_max - native_min)
        self.water_min = float(native_min[self.hws])
        self.water_max = float(native_max[self.hws])
        self.head_min = float(native_min[self.head])
        self.head_max = float(native_max[self.head])

        self.room_cells = np.zeros(self.n)
        self.exterior = np.zeros(self.n)
        grid = np.asarray(m.get("zone_map"))
        if grid.ndim == 2:
            labels, total = ndimage.label(grid == 0)
            if min(zones) >= 1 and max(zones) <= total:
                self.room_cells = np.bincount(labels.ravel(), minlength=total + 1)[zones]
                near = ndimage.binary_dilation(grid == 2, iterations=2)
                self.exterior = np.bincount(labels[near], minlength=total + 1)[zones]
        self.is_ext = (self.exterior > 0) if np.any(self.room_cells > 0) else np.ones(self.n, dtype=bool)
        self.ones = np.ones(self.n)
        self.zeros = np.zeros(self.n)
        self.vent_horizon = np.arange(60)
        self.supply_grid = np.arange(285., 306., 1.) if self.cfg.dense_supply else np.arange(285., 294., 2.)
        self.heat_only = np.array([305.])
        self.reset()

    def reset(self) -> None:
        """Restore initial thermal priors, observers, and episode state."""
        self.theta = np.tile([.018, .115, .31, .05, .3, .08], (self.n, 1))
        self.P = np.tile(np.diag([1e-5, 1e-3, 1e-3, 1e-3, 1e-2, 1e-3]), (self.n, 1, 1))
        self.cold_protection = np.ones(self.n, dtype=bool)
        self.observer = None
        if self.cfg.room_setback:
            self.observer = DepartureObserver(self.room_cells, self.cfg.conservative_exits,
                                              self.cfg.transient_guard)
        self.setback = np.zeros(self.n)
        self.start_gain = None
        self.morning = []
        self.check_exit = None
        self.capacity_fit = None
        self.room_limit = None
        if self.cfg.reconcile_heat:
            self.return_fraction = np.zeros(self.k)
            self.outdoor_component = np.zeros(self.k)
            self.supply_limit = np.zeros(self.k)
            self.coil_fraction = np.zeros(self.n)
            self.coil_water = self.water_min
        self._pre_cool_q = np.zeros(self.n)
        self.t = 0
        self.prev_y = self.slab = self.history_phi = None
        self.last_y = np.full(self.n, 295.0)
        self.last_oats = np.full(self.k, 290.0)
        self.last_water = 330.0
        self.last_full = np.full(self.n, 500.0)
        self.last_flow = np.zeros(self.n)
        self.last_discharge = np.zeros(self.n)
        self.bias = np.zeros(self.n)
        self.error_scale = np.full(self.n, .12)
        self.start_heat = np.zeros(self.n, bool)
        self.start_cool = np.zeros(self.n, bool)
        self.day = None
        self.yesterday_hot = self.today_hot = False
        self.cool_steps = 0
        self.weather_history = np.full(288, np.nan)
        self.seen_today = self.holiday = self.left = False
        self.max_occupants = 0.
        self.occupancy_scale = 1
        self.predicted_pair = None
        self.prediction_error = np.full((2, self.n), .06)
        self.forecast_tick = -2
        self.pending_forecasts = [None, None]
        self.risk_variance = np.full(self.n, .20 ** 2)
        self.guard_error = self.error_scale
        self.late_arrival = False

    def decode(self, value, field):
        """Convert normalized observation values back to native physical units."""
        stats = self.norm.get(field)
        if stats is None:
            return value
        return value * stats["sample_std"] + stats["sample_mean"]

    def regret_rates(self, tick, day):
        """Return normalized marginal regret weights (c_e, c_g) per J for electricity and gas."""
        hour = (tick // 12) % 24
        pe_cents = WEEKDAY_PRICE[hour] if day < 5 else WEEKEND_PRICE[hour]
        pe = pe_cents / 3.6e8
        ce = CARBON_BY_HOUR[hour] / 3.6e9
        max_e_cost = pe * (80000.0 * self.k)
        max_g_cost = GAS_PRICE_J * (205000.0 * self.k)
        max_e_carb = ce * (80000.0 * self.k)
        max_g_carb = GAS_CARBON_J * (205000.0 * self.k)
        c_e = 0.2 * (pe / (max_e_cost + max_g_cost) + ce / (max_e_carb + max_g_carb))
        c_g = 0.2 * (GAS_PRICE_J / (max_e_cost + max_g_cost) + GAS_CARBON_J / (max_e_carb + max_g_carb))
        return c_e, c_g

    def schedule(self, obs, outdoor):
        """Decode cyclic time, occupancy count, holiday state, and steps until next open."""
        def phase(prefix, period):
            s = float(obs[self.index[prefix + "_sin_000"]])
            c = float(obs[self.index[prefix + "_cos_000"]])
            if not (math.isfinite(s) and math.isfinite(c)):
                return 0
            return round(period * math.atan2(s, c) / (2. * math.pi)) % period
        day, tick = phase("dow", 7), phase("hod", 288)
        if self.day != day:
            if self.day is not None:
                self.yesterday_hot = self.today_hot or self.cool_steps >= 12
            self.day, self.today_hot, self.cool_steps = day, False, 0
            self.seen_today = self.holiday = self.left = False
        self.today_hot |= outdoor > 295.
        count = float(obs[self.index["num_occupants"]])
        if not math.isfinite(count):
            count = 0.0
        elif self.observer is not None:
            if self.t == 0 and -1. < count < 0. and not (day < 5 and self.open < tick < self.close):
                self.occupancy_scale = max(1, round(1. / (1. + count)))
            count = max(0, round(count * self.occupancy_scale + self.occupancy_scale - 1))
        if self.cfg.schedule_edges and self.close <= tick < self.close + 6:
            count = 0.
        scheduled = day < 5 and self.open <= tick < self.close
        wait = 12 * .979
        if self.cfg.economic_dispatch and self.max_occupants >= 12 and not self.late_arrival:
            wait = min(wait, math.ceil(math.log(.0002) / (self.max_occupants * math.log(35. / 36.))))
            if count > 0 and not self.seen_today and tick > self.open + wait:
                self.late_arrival = True
        self.max_occupants = max(self.max_occupants, count)
        self.seen_today |= count > 0.
        if scheduled and not self.seen_today and self.open + wait <= tick < 144:
            self.holiday = True
        if scheduled and count <= 0 and tick >= 156:
            self.left = True
        occupied = count > 0 or (scheduled and not self.holiday and not self.left)
        until = min((d * 288 + self.open - tick) for d in range(8)
                    if (day + d) % 7 < 5 and d * 288 + self.open - tick > 0)
        return tick, scheduled, occupied, until, count

    def features(self, y, slab, outdoor, scheduled):
        """Construct the 6-element thermal regression feature vector for each zone."""
        heat = self.last_flow * (self.last_discharge - y) / 1000.
        return np.column_stack((outdoor - y, heat, slab - y, y.mean() - y,
                                self.ones * scheduled, self.ones))

    def estimate(self, y, outdoor, scheduled, near):
        """Update the 6-parameter per-zone RLS thermal model and predict one-step air temperature."""
        if self.prev_y is None:
            valid = self.room_cells > 50
            scale = 1. - .65 * np.clip((outdoor - 278.) / 15., 0., 1.)
            self.theta[valid, 0] = np.clip(1.1 * self.exterior[valid] / self.room_cells[valid], 0., .05)
            self.theta[valid, 1] = np.clip(scale * 1000. / self.room_cells[valid], .01, .5)
            if self.cfg.capacity_prior:
                # Set an initial heating-gain prior from zone area and design airflow.
                capacity = .04 * 23. * self.room_cells[valid] + self.last_full[valid]
                minimum = np.clip(1000. / capacity, .01, .5)
                self.theta[valid, 1] = np.maximum(self.theta[valid, 1], minimum)
            self.slab = y.copy()
        if self.history_phi is not None:
            # Align stored features from step t-2 with the delayed zone temperature response.
            phi = self.history_phi
            dy = y - self.prev_y
            ok = np.isfinite(dy) & (np.abs(dy) < 3.)
            residual = dy - np.sum(phi * self.theta, axis=1)
            self.bias[ok] += np.clip(residual[ok] - self.bias[ok], -.5, .5) / self.cfg.tau_bias
            if near:
                self.error_scale[ok] += (np.minimum(1., np.abs(residual[ok])) - self.error_scale[ok]) / 24.
            proj = np.einsum("zij,zj->zi", self.P, phi)
            gain = proj / (.9995 + np.sum(phi * proj, axis=1))[:, None]
            self.theta[ok] += gain[ok] * np.clip(residual[ok], -.5, .5)[:, None]
            self.theta[:, :4] = np.clip(self.theta[:, :4], [0., .002, 0., 0.], [.05, .5, .8, .3])
            self.P[ok] = ((self.P - gain[:, :, None] * proj[:, None, :]) / .9995)[ok]
            self.P /= np.maximum(1., np.trace(self.P, axis1=1, axis2=2))[:, None, None]
        if not near:
            self.bias.fill(0.)
        self.slab += (y - self.slab) / 24.
        phi = self.features(y, self.slab, outdoor, scheduled)
        x = y.copy() if self.t == 0 else y + np.sum(phi * self.theta, axis=1) + self.bias
        self.history_phi = phi if self.t > 0 else None
        self.prev_y = y.copy()
        return x

    def interval(self, x, outdoor, scheduled, occupied, until, lower, upper, heat_cap, cool_cap):
        """Compute feasible thermal power bounds [qlo, qhi] in kW across the planning horizon."""
        cfg = self.cfg
        qlo = np.full(self.n, -np.inf)
        qhi = np.full(self.n, np.inf)
        if occupied or until <= 2:
            # Estimate linear sensitivity by comparing 0 kW and 1 kW two-step rollouts.
            free = forecast(self.theta, x, self.slab, outdoor, scheduled, 2, self.zeros, 0)
            unit = forecast(self.theta, x, self.slab, outdoor, scheduled, 2, self.ones, 0)
            gain = np.maximum(unit - free, 1e-4)
            free += 2. * self.bias
            if cfg.trajectory_cost and occupied:
                self.next_free = forecast(self.theta, x, self.slab, outdoor, scheduled, 1, self.zeros, 0) + self.bias
            qlo, qhi = (lower - free) / gain, (upper - free) / gain
            if cfg.coupled:
                b, d = self.theta[:, 1], self.theta[:, 3]
                diagonal = np.maximum(gain - d * b.mean(), 1e-4)
                for _ in range(2):
                    heat = np.clip(np.maximum(qlo, np.minimum(0., qhi)), -cool_cap, heat_cap)
                    peers = d * np.mean(b * heat)
                    qlo, qhi = (lower - free - peers) / diagonal, (upper - free - peers) / diagonal
                self.forecast_intercept, self.forecast_gain = free + peers, diagonal
        elif until < 432:
            if (cfg.precool_guard and until <= 24 and np.any(x > self.lo + 0.8)) or self.t % 3 == 0 or self.t == 0:
                n = min(until, 192)
                free = forecast(self.theta, x, self.slab, outdoor, 0., n, self.zeros, 0)
                unit = forecast(self.theta, x, self.slab, outdoor, 0., n, self.ones, 2)
                gain = np.maximum(unit - free, 0.)
                if self.t % 3 == 0 or self.t == 0:
                    if until <= cfg.max_heat_lead:
                        self.start_heat = free + cfg.capacity_fraction * gain * heat_cap < lower
                    else:
                        self.start_heat.fill(False)
                if cfg.precool_guard:
                    self.start_cool = (free - cfg.capacity_fraction * gain * cool_cap > upper) & (~self.start_heat) & (x > self.lo + 0.8)
                    q_cool_need = (upper - free) / np.maximum(gain, 1e-4)
                    self._pre_cool_q = np.maximum(-cool_cap, np.minimum(0.0, q_cool_need * 1.15))
                else:
                    self.start_cool = (free - cfg.capacity_fraction * gain * cool_cap > upper) & ~self.start_heat
            heat_frac = cfg.capacity_fraction if cfg.schedule_edges else 1.
            qlo[self.start_heat] = heat_cap[self.start_heat] * heat_frac
            if cfg.precool_guard:
                if np.any(self.start_cool):
                    qhi[self.start_cool] = self._pre_cool_q[self.start_cool]
                    free2 = forecast(self.theta, x, self.slab, outdoor, 0., 2, self.zeros, 0) + 2. * self.bias
                    unit2 = forecast(self.theta, x, self.slab, outdoor, 0., 2, self.ones, 0)
                    gain2 = np.maximum(unit2 - free2, 1e-4)
                    qlo = np.maximum(qlo, np.minimum(0.0, (self.lo + 0.35 - free2) / gain2))
            else:
                qhi[self.start_cool] = -cool_cap[self.start_cool]
        else:
            self.start_heat.fill(False)
            self.start_cool.fill(False)
        if cfg.schedule_edges and not occupied and outdoor < 253.15 and until <= min(36, cfg.max_heat_lead):
            emergency = x < lower - 8.5
            if cfg.recovery_reserve:
                # Account for reduced convective heating capacity as zone air warms toward setpoint.
                lift = (DISCHARGE_MAX - lower) / np.maximum(.5, DISCHARGE_MAX - x)
                available = np.minimum(1., lift) * heat_cap * cfg.capacity_fraction
                rise = np.maximum(.05, self.theta[:, 1] * available)
                reserve = 3. + np.ceil(2. * (lower - x) / rise)
                emergency &= until <= reserve
            qlo = np.maximum(qlo, np.where(emergency, heat_cap, -np.inf))
        if cfg.load_matching and not occupied and 3 < until <= cfg.max_heat_lead:
            # Delay morning preheating until the remaining time fits the required recovery margin.
            heating = qlo > 0.
            if np.any(heating):
                lift = (DISCHARGE_MAX - lower) / np.maximum(.5, DISCHARGE_MAX - x)
                available = heat_cap * np.clip(lift, 0., 1.) * cfg.capacity_fraction
                rise = np.maximum(.05, self.theta[:, 1] * available)
                # Reserve steps for envelope conduction losses and slab heat absorption.
                reserve = 6. + np.ceil(4. * np.maximum(0., lower - x) / rise)
                qlo = np.where(heating & (until > reserve), -np.inf, qlo)
        if cfg.recovery_qp and not occupied and 2 < until <= 48 and np.any(x > self.lo + .8):
            # Preserve preheating requirements for zones already demanding heat.
            cooling = opening_cooling(x, self.slab, self.theta, self.bias, outdoor,
                                      upper, cool_cap, until)
            qhi = np.where(qlo > 0., np.inf, cooling)
        qlo = np.minimum(qlo, heat_cap)
        return qlo, np.maximum(qlo, np.maximum(qhi, -cool_cap))

    def _solve_plant(self, x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo, c_e, c_g, p_cap=2000., is_ext=None):
        if self.cfg.exact_physics:
            ext_arr = np.ones(len(x), dtype=bool) if is_ext is None else is_ext
            return plant_choice_v2(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo, c_e, c_g, p_cap, ext_arr)
        return plant_choice_orig(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo)

    def dispatch_cost(self, g, x, outside, plan, flow, water_flow, discharge, margin, c_e, c_g):
        """Estimate normalized operating cost and comfort regret for a candidate AHU dispatch."""
        sat, pressure, recirc = plan
        if self.cfg.exact_physics:
            fsum = flow.sum()
            ret = float(np.sum(flow * x) / fsum) if fsum > 1e-9 else float(x.mean())
            mixed = recirc * ret + (1. - recirc) * outside
            supply = min(mixed, sat)
            fan_w = fsum / AIR * pressure * (2. - recirc) / 0.9
            chiller_w = fsum * max(mixed - supply, 0.) / 3.5
            max_wf = float(np.max(water_flow)) if len(water_flow) else 0.0
            pump_w = 0.0
            if max_wf > 0.0:
                head_bar = min(20.0, max(0.02, (max_wf / WATER) ** 2))
                pump_w = (float(np.sum(water_flow)) / 4.18e6) * (head_bar * 1e5 / 0.98)
            reheat_w = float(np.maximum(0., flow * (discharge - supply)).sum())
            energy_cost = c_e * (fan_w + chiller_w + pump_w) + c_g * reheat_w
        else:
            mixed = recirc * x.mean() + (1. - recirc) * outside
            supply = min(mixed, sat)
            fan = flow.sum() / AIR * pressure * (2. - recirc) / .9
            chiller = flow.sum() * max(mixed - supply, 0.) / 3.5
            reheat = np.maximum(0., flow * (discharge - supply)).sum()
            power = 2. * (fan + chiller) + reheat
            energy_cost = .4 * power / ((2. * 80000. + 205000.) * self.k)

        predicted = self.forecast_intercept[g] + self.forecast_gain[g] * flow * (discharge - x) / 1000.
        deviation = np.maximum(0., np.maximum(self.lo + margin - predicted, predicted - self.hi + margin))
        regret = np.where(deviation <= 5., deviation / 5., 1. + ((deviation - 5.) / 5.) ** 2)
        if self.cfg.trajectory_cost:
            first = self.next_free[g] + self.theta[g, 1] * flow * (discharge - x) / 1000.
            gap = np.maximum(0., np.maximum(self.lo + margin - first, first - self.hi + margin))
            first_regret = np.where(gap <= 5., gap / 5., 1. + ((gap - 5.) / 5.) ** 2)
            regret = 0.5 * (first_regret + regret)
        comfort = self.cfg.w_comf * .6 * regret.sum() / self.n
        return energy_cost + comfort

    def economic_choice(self, g, x, full, qlo, qhi, outside, water, cold, plan, values, lower, upper, c_e, c_g):
        """Compare nominal dispatch, relaxed bands, fan pressure caps, and turning the AHU off."""
        cfg = self.cfg
        is_ext_g = self.is_ext[g] if cfg.ext_aware else self.cold_protection[g]
        margin = cfg.margin_scale * np.clip(.035 + .8 * self.guard_error[g], .05, .20) - self.setback[g]
        if self.sequence_active:
            return self.sequence_choice(g, x, full, qlo, qhi, outside, water, cold, plan, values,
                                        lower, upper, margin, c_e, c_g)
        best = self.dispatch_cost(g, x, outside, plan, values[2], values[1], values[3], margin, c_e, c_g)
        candidates = []
        if cfg.multi_economic:
            fg = self.forecast_gain[g]
            band_qlo = qlo - (lower[g] - self.lo + self.setback[g]) / fg
            band_qhi = qhi + (self.hi - upper[g] + self.setback[g]) / fg
            candidates.append((qlo - .12 / fg, qhi + .12 / fg, 2000.))
            candidates.append((band_qlo, band_qhi, 2000.))
            if cfg.pressure_capping and plan[1] > 210.:
                p_mid = max(200., 0.45 * plan[1])
                candidates.append((qlo, qhi, 200.))
                candidates.append((qlo, qhi, p_mid))
                candidates.append((band_qlo, band_qhi, 200.))
                candidates.append((band_qlo, band_qhi, p_mid))
        else:
            relax = .12 / self.forecast_gain[g]
            candidates.append((qlo - relax, qhi + relax, 2000.))
            if cfg.pressure_capping and plan[1] > 210.:
                candidates.append((qlo, qhi, 200.))
                candidates.append((qlo, qhi, max(200., 0.45 * plan[1])))

        for low, high, p_cap in candidates:
            if np.any(low > 0.) or np.any(high < 0.):
                sats = self.supply_grid if np.any(high < 0.) else self.heat_only
                alt, v = self._solve_plant(
                    x, full, low, high, outside, water, sats, cold,
                    self.lo + cfg.heat_margin, c_e, c_g, p_cap=p_cap, is_ext=is_ext_g
                )
                cost = self.dispatch_cost(g, x, outside, alt, v[2], v[1], v[3], margin, c_e, c_g)
                if cost < best:
                    plan, values, best = alt, v, cost

        off_cost = self.dispatch_cost(g, x, outside, (305., 0., .7), self.zeros[g], self.zeros[g], x, margin, c_e, c_g)
        return (None, None) if off_cost < best else (plan, values)

    def sequence_choice(self, g, x, full, qlo, qhi, outside, water, cold, plan, values,
                        lower, upper, margin, c_e, c_g):
        """Select optimal AHU candidate over a 3-stage trajectory horizon."""
        options = [(None, None), (plan, values)]
        gain = self.forecast_gain[g]
        raw_lo = qlo - (lower[g] - self.lo + self.setback[g]) / gain
        raw_hi = qhi + (self.hi - upper[g] + self.setback[g]) / gain
        requests = [(raw_lo, raw_hi, 2000.)]
        if plan[1] > 210.:
            requests.append((qlo, qhi, max(200., 0.45 * plan[1])))
        # Include an immediate one-step band recovery candidate.
        instant_gain = self.theta[g, 1]
        requests.append(((lower[g] - self.next_free[g]) / instant_gain,
                         (upper[g] - self.next_free[g]) / instant_gain, 2000.))
        for lo, hi, limit in requests:
            if np.any(lo > 0.) or np.any(hi < 0.):
                sats = self.supply_grid if np.any(hi < 0.) else self.heat_only
                options.append(self._solve_plant(x, full, lo, hi, outside, water, sats, cold,
                                                 self.lo + self.cfg.heat_margin, c_e, c_g, p_cap=limit,
                                                 is_ext=self.cold_protection[g]))
        if self.cfg.allocate_terminals:
            options.append(economic_terminals(
                x, self.slab[g], self.theta[g], self.bias[g], outside, self.building_mean,
                full, self.lo + margin, self.hi - margin, water, plan[1], plan[0], plan[2],
                c_e, c_g, self.cfg.w_comf * .6 / self.n))
        flows = np.zeros((len(options), len(x)))
        outlets = np.zeros_like(flows)
        energy = np.zeros(len(options))
        for i, (setting, v) in enumerate(options[1:], 1):
            sat, pressure, recirc = setting
            _, wf, air, discharge = v
            flows[i], outlets[i] = air, discharge
            volume = air.sum()
            ret = np.dot(air, x) / volume
            mixed = recirc * ret + (1. - recirc) * outside
            supply = min(mixed, sat)
            fan = volume / AIR * pressure * (2. - recirc) / .9
            chiller = volume * (mixed - supply) / 3.5
            head = np.clip((wf.max() / WATER) ** 2, .02, 20.)
            pump = wf.sum() / 4.18e6 * head * 1.e5 / .98
            energy[i] = c_e * (fan + chiller + pump) + c_g * np.maximum(0., air * (discharge - supply)).sum()
        best = choose_sequence(x, self.slab[g], self.theta[g], self.bias[g], outside, self.building_mean,
                               self.n, 1., self.lo + margin, self.hi - margin, flows, outlets, energy,
                               self.cfg.w_comf * .6 / self.n)
        return options[best]

    def blend_temperature(self, y, estimate, tick):
        """Fuse linear RLS predictions with the physics heat-balance observer and update uncertainty."""
        if self.forecast_tick == tick - 1 and self.predicted_pair is not None:
            residual = np.minimum(np.abs(self.predicted_pair - y), .5)
            self.prediction_error += (residual - self.prediction_error) / 12.
        self.forecast_tick = tick
        balance = self.observer.one_step(y)
        self.predicted_pair = np.stack((estimate, balance))
        linear_error, balance_error = self.prediction_error
        fraction = linear_error / (.01 + linear_error + balance_error)
        valid = (self.room_cells > 50) & (np.abs(balance - y) < 3.)
        fused = estimate + np.where(valid, fraction * (balance - estimate), 0.)
        if self.cfg.measured_margins:
            # Compare against the two-step-delayed forecast stored when actions were issued.
            past = self.pending_forecasts[self.t % 2]
            if past is not None and past[0] == self.t - 2:
                innovation = np.minimum(np.abs(y - past[1]), 1.)
                self.risk_variance += (innovation ** 2 - self.risk_variance) / 12.
                # Widen safety margin when the fused and balance predictions diverge.
                uncertainty = np.sqrt(self.risk_variance) + np.abs(fused - balance)
                self.guard_error = np.where(valid, np.minimum(uncertainty, self.error_scale),
                                            self.error_scale)
            else:
                self.risk_variance.fill(.20 ** 2)
        return fused

    def realized_outlet(self, y):
        """Recompute realized VAV discharge temperatures from actual mixed return air."""
        delivered = self.last_discharge.copy()
        for a, group in enumerate(self.groups):
            flow = self.last_flow[group]
            volume = flow.sum()
            if volume <= 0.:
                continue
            returned = np.dot(flow, y[group]) / volume
            mixed = self.return_fraction[a] * returned + self.outdoor_component[a]
            supply = min(self.supply_limit[a], mixed)
            lift = self.coil_fraction[group] * (self.coil_water - supply)
            delivered[group] = np.minimum(DISCHARGE_MAX, supply + lift)
        return delivered

    def startup_balance(self, y, full, oats, native, discrete, dampers, valves, tick, previous_heat):
        """Refine AHU static pressure and dampers from early morning cooldown observations."""
        o = self.observer
        i = tick - self.open
        area = self.room_cells * .04
        safe = np.maximum(1., o.air_scale)
        rate, prior = o.signal[:, 1] / safe, o.signal[:, 2] / safe
        heat = o.last_heat
        if i == 0:
            self.start_gain = None
            g = (rate - prior) / np.minimum(-1., heat)
            valid = ((np.abs(previous_heat) < 1.) & (rate < -.5) & (np.abs(prior) < .08)
                     & (area * g > 1. / 35.) & (area * g < 1. / 16.) & (area > 2.))
            if not np.any(valid):
                return
            self.start_gain = np.where(valid, g, 0.)
            self.persistence = 12.06 * area * self.start_gain
        if self.start_gain is None:
            return
        gain = self.start_gain
        if i == 1:
            fitted = (rate - gain * (heat - previous_heat)) / np.minimum(-.1, prior)
            self.start_gain = gain = np.where(np.abs(fitted - self.persistence) < .05, gain, 0.)
            self.persistence = np.clip(fitted, .3, .8)
        # Include startup internal heat gains from lighting and equipment at occupancy open.
        jump = 8. * area
        change = o.flow * (o.outlet - y) - heat + (jump if i == 1 else 0.)
        pending = (self.persistence * rate + gain * change) / (1. + gain * o.flow)
        state = y + pending
        net = (jump if i == 0 else 0.) - o.flow * (o.outlet - state)
        free = state + self.persistence * pending + gain * net
        target = self.hi - (.24 if i == 0 else .14)
        for a, g in enumerate(self.groups):
            sat = native[self.sat[a]]
            if (not discrete[a] or np.any(valves[g]) or oats[a] < self.hi
                    or sat >= target - 1. or native[self.recirc[a]] < .69):
                continue
            base = self.last_flow[g]
            valid = (gain[g] > 0.) & (state[g] > self.lo) & (state[g] < self.hi + .75)
            if not np.any(valid):
                continue
            request = (free[g] - target) / (np.maximum(gain[g], 1.e-6) * (target - sat))
            # Clamp airflow changes relative to the prior step to avoid abrupt oscillations.
            want = np.where(valid, np.clip(request, .55 * base, np.minimum(1.4 * base, full[g])), base)
            ratio = np.clip(np.max(want / full[g]), math.sqrt(.1), 1.)
            flow = np.maximum(want, .1 * ratio * full[g])
            mixed = .7 * np.dot(flow, state[g]) / flow.sum() + .3 * oats[a]
            if mixed >= sat:
                native[self.press[a]] = 2000. * ratio ** 2
                dampers[g] = flow / (ratio * full[g])
                self.last_flow[g] = flow

    def opening_flow(self, y, full, oats, native, discrete, dampers, valves, tick):
        """Trim opening airflow when zones are already cooling into the comfort band."""
        state, free, gain = self.observer.inverse_load(y, tick, self.open)
        target = self.hi - .25 * (self.hi - self.lo)
        for a, g in enumerate(self.groups):
            sat = native[self.sat[a]]
            if (not discrete[a] or np.any(valves[g]) or oats[a] < self.hi
                    or sat >= target - .5):
                continue
            flow = self.last_flow[g]
            demand = np.maximum(0., free[g] - target) / (gain[g] * (target - sat))
            # Cap opening reduction at 25% because early transient estimates are noisy.
            limit = np.maximum(.75 * flow, demand)
            valid = (self.room_cells[g] > 50) & (state[g] < self.hi) & (y[g] > self.hi)
            want = np.where(valid, np.minimum(flow, limit), flow)
            if np.any(want < flow):
                ratio = max(math.sqrt(.1), np.max(want / full[g]))
                capacity = full[g] * ratio
                actual = np.maximum(.1 * capacity, want)
                recirc = native[self.recirc[a]]
                mixed = recirc * np.dot(state[g], actual) / actual.sum() + (1. - recirc) * oats[a]
                if mixed >= sat:
                    native[self.press[a]] = min(2000., 2000. * ratio ** 2)
                    dampers[g] = actual / capacity
                    self.last_flow[g] = actual

    def trim_terminals(self, y, x, full, oats, water, native, discrete, dampers, valves, tick):
        """Trim occupied damper airflows, reheat valves, and chiller reset via heat balance."""
        obs = self.observer
        state, free, gain = obs.inverse_load(y, tick, self.open)
        # Reserve margin for sensor noise plus one nominal 70 W occupant step.
        reserve = np.maximum(.035, np.abs(x - state) + gain * (3. * obs.noise + 70.))
        confident = (self.room_cells > 50) & (reserve < .20)
        if self.cfg.cooling_observer and np.min(oats) >= self.hi:
            # Add the 70 W arrival reserve only during hours when late arrivals occur.
            stable = (state > self.hi - .5) & (free > self.hi) & (self.setback == 0.)
            uncertainty = np.abs(x - state) + gain * (4. * obs.noise + 70. * (tick < 13 * 12 + 2))
            reserve = np.where(stable & confident, np.minimum(reserve, np.maximum(.025, uncertainty)), reserve)
            # Apply small probe excitations during steady cooling to keep sensitivity observable.
            if tick in (self.open + 36, self.open + 60):
                excitation = np.minimum(.4, np.maximum(0., free - state) * .55)
                measurable = (70. > .025 * obs.air_scale)
                reserve = np.where(stable & confident & measurable, reserve + excitation, reserve)
        lower = self.lo + reserve - self.setback
        upper = self.hi - reserve + self.setback
        for a, g in enumerate(self.groups):
            if not discrete[a] or not np.any(confident[g]):
                continue
            sat, rec = native[self.sat[a]], native[self.recirc[a]]
            air, wf = self.last_flow[g], valves[g]
            ret = np.dot(air, state[g]) / air.sum()
            supply = min(sat, rec * ret + (1. - rec) * oats[a])
            lower_q = (lower[g] - free[g]) / gain[g]
            upper_q = (upper[g] - free[g]) / gain[g]
            # Preserve economizer cooling allocations when outdoor air handles the load.
            cooling = (upper_q < 0.) & (sat < upper[g] - .5) & (sat <= supply)
            heating = (wf > 0.) & (supply < lower[g]) & ~cooling & (lower_q > 0.)
            want_heat = np.maximum(0., lower_q) / np.maximum(.5, DISCHARGE_MAX - lower[g])
            want_cool = np.maximum(0., -upper_q) / np.maximum(.5, upper[g] - sat)
            required = np.where(heating, want_heat, np.where(cooling, want_cool, air))
            want = np.where(confident[g], np.minimum(required, air), air)
            want = np.where(confident[g] & cooling, np.minimum(full[g], required), want)
            # Size common AHU static pressure to the zone requiring the highest flow ratio.
            ratio = max(math.sqrt(.1), np.max(want / full[g]))
            capacity = full[g] * ratio
            new_flow = np.maximum(.1 * capacity, want)
            new_ret = np.dot(new_flow, state[g]) / new_flow.sum()
            new_supply = min(sat, rec * new_ret + (1. - rec) * oats[a])
            if abs(new_supply - supply) > .1:
                continue
            lift = max(.01, water - new_supply)
            coil = np.maximum(0., lower_q + new_flow * (lower[g] - new_supply))
            new_wf = np.where(confident[g] & heating, np.minimum(wf, coil / lift), wf)
            new_wf[confident[g] & cooling] = 0.
            discharge = np.minimum(DISCHARGE_MAX, new_supply + lift * np.minimum(1., new_wf / new_flow))
            native[self.press[a]] = min(2000., 2000. * ratio ** 2)
            dampers[g], valves[g] = new_flow / capacity, new_wf
            self.last_flow[g], self.last_discharge[g] = new_flow, discharge
            if (self.cfg.cooling_observer and rec >= .699 and sat <= new_supply and not np.any(new_wf)
                    and np.all(confident[g]) and oats[a] >= self.hi):
                setting, pressure, exact = chilled_air_reset(
                    new_flow, full[g], state[g], free[g], gain[g], lower[g], upper[g],
                    oats[a], sat, native[self.press[a]])
                native[self.sat[a]], native[self.press[a]] = setting, pressure
                self.last_flow[g], self.last_discharge[g] = exact, setting
                dampers[g] = exact / (full[g] * math.sqrt(pressure / 2000.))

    def morning_load(self, y, tick, count, outdoor, scheduled):
        """Record morning temperature transients and infer per-zone occupancy caps at 13:05."""
        finish = 13 * 12 + 1
        if not scheduled or tick == self.open or tick >= self.close:
            self.room_limit = None
            self.morning.clear()
            self.capacity_fit = self.check_exit = None
        elif tick > finish and self.observer.drop < 0:
            self.room_limit = self.capacity_fit = self.check_exit = None
        if not scheduled or not self.open <= tick <= finish or self.prev_y is None:
            return
        if tick != self.open + len(self.morning):
            self.morning.clear()
            return
        gain = .32 * self.room_cells if tick >= self.open + 2 else self.zeros
        self.morning.append((y - self.prev_y, self.observer.last_heat + gain, count, outdoor))
        if tick != finish or self.open + 24 > finish or count <= 0:
            return
        rates, loads, counts, weather = zip(*self.morning)
        seats = math.ceil(self.observer.peak / self.n)
        if (seats not in (1, 2) or count < .70 * seats * self.n or counts[0]
                or np.mean(weather) < self.hi or np.any(np.diff(counts[:-1]) < 0) or counts[-1] > counts[-2]):
            return
        # Align occupancy increments at step t with temperature response measured at step t+1.
        limits, self.capacity_fit = arrival_limits(np.array(rates), np.array(loads), np.diff(counts[:-1], prepend=0),
                                .04 * self.room_cells, seats)
        if limits.sum() >= counts[-2]:
            self.room_limit = limits

    def verify_drop(self, y, tick, before, prior_drop, previous_heat):
        """Cross-check ambiguous afternoon departures using a centered 3-step heat-balance pulse."""
        if self.capacity_fit is None or tick < 13 * 12 + 1:
            return
        observer = self.observer
        area = .04 * self.room_cells
        jump = observer.last_heat - previous_heat
        rate = y - self.prev_y
        innovation = area * self.capacity_fit * rate - (12.06 / 23.) * observer.signal[:, 2] - jump
        assigned = observer.departures - before
        if self.check_exit is not None:
            left, middle, changes, unused, taken = self.check_exit
            if left is not None and unused > 0:
                pulse = middle - .5 * (left + innovation)
                steady = (np.maximum(changes, np.abs(jump)) <= 350.)
                available = steady & ~taken & (assigned == 0)
                seats = math.ceil(observer.peak / self.n)
                available &= (observer.departures < seats) & (self.setback == 0.)
                departures = np.zeros(self.n, dtype=np.int32)
                departures[available & (np.abs(pulse + 70.) < 14.)] = 1
                if seats == 2 and unused >= 2:
                    double = (observer.departures == 0) & (np.abs(pulse + 140.) < 20.)
                    departures[available & double] = 2
                # Cap confirmed departures by the remaining unassigned building-level drop.
                if 0 < departures.sum() <= unused:
                    observer.departures += departures
                    observer.uncontested += departures
            previous = np.where(changes <= 350., middle, np.nan)
        else:
            previous = None
        unused = prior_drop - int(assigned.sum())
        self.check_exit = (previous, innovation, np.abs(jump), unused, assigned > 0)

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        """Compute normalized continuous and discrete HVAC commands for the current step."""
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        cfg = self.cfg

        y = self.decode(obs[self.t_idx], "zone_air_temperature_sensor")
        oats = np.array([self.decode(v, s) for v, s in zip(obs[self.o_idx], self.o_names)])
        water = self.decode(obs[self.index["hws_supply_water_temperature_sensor"]], "supply_water_temperature_sensor")
        full_raw = AIR * self.decode(obs[self.f_idx], "supply_air_flowrate_setpoint")

        if cfg.robust_guards:
            y = np.where(np.isfinite(y), y, self.last_y)
            self.last_y = y.copy()
            oats = np.where(np.isfinite(oats), oats, self.last_oats)
            self.last_oats = oats.copy()
            if not math.isfinite(water):
                water = self.last_water
            self.last_water = water
            full_raw = np.where(np.isfinite(full_raw) & (full_raw > 1e-5), full_raw, self.last_full)
            self.last_full = full_raw.copy()

        water = max(self.water_min, water)
        outdoor = float(np.mean(oats))
        full = np.maximum(1e-5, full_raw)

        tick, scheduled, occupied, until, count = self.schedule(obs, outdoor)
        previous_heat = self.zeros
        if self.observer is not None:
            delivered = self.realized_outlet(y) if cfg.reconcile_heat else self.last_discharge
            if cfg.cooling_observer:
                before = self.observer.departures.copy()
                prior_drop = self.observer.drop
                previous_heat = self.observer.last_heat
            self.observer.observe(y, self.prev_y, self.last_flow, delivered,
                                  int(count), tick, self.open, self.close, self.t)
            if cfg.cooling_observer:
                self.morning_load(y, tick, int(count), outdoor, scheduled)
                if self.capacity_fit is not None:
                    self.verify_drop(y, tick, before, prior_drop, previous_heat)
            self.setback.fill(0.)
            if scheduled and occupied and count > 0:
                empty = self.observer.vacant()
                self.setback[empty] = cfg.room_setback
                if cfg.deep_setback:
                    seats = max(1, math.ceil(self.observer.peak / self.n))
                    certain = empty & (self.observer.uncontested >= seats)
                    self.setback[certain] += cfg.room_setback
                    if self.room_limit is not None:
                        clear = (self.room_limit < seats) & (self.observer.uncontested >= self.room_limit)
                        if (self.n - np.count_nonzero(clear | empty)) * seats >= count:
                            self.setback[clear] = 2. * cfg.room_setback
        c_e, c_g = self.regret_rates(tick, self.day if self.day is not None else 0)
        x = self.estimate(y, outdoor, scheduled, occupied or until <= 24)
        self.guard_error = self.error_scale
        vent_preview = None
        if cfg.storage_vent and (scheduled or until <= len(self.vent_horizon)) and outdoor < x.max() - 1.:
            horizon = tick + self.vent_horizon
            indices = horizon % 288
            previous = self.weather_history[indices]
            yesterday_now = self.weather_history[tick]
            anomaly = outdoor - yesterday_now if np.isfinite(yesterday_now) else 0.
            predicted = np.where(np.isfinite(previous), previous + anomaly * np.exp(-self.vent_horizon / 72.), outdoor)
            predicted[0] = outdoor
            work = ((self.day + horizon // 288) % 7 < 5) & (indices >= self.open) & (indices < self.close)
            if self.holiday or self.left:
                work[horizon < 288] = False
            if np.any(work):
                vent_preview = (predicted, work)
        self.weather_history[tick] = outdoor
        if cfg.balance_forecast and occupied and self.open + 5 < tick < self.close:
            x = self.blend_temperature(y, x, tick)

        self.sequence_active = cfg.sequence_mpc and scheduled and occupied and self.close - tick > 6
        if self.sequence_active:
            self.building_mean = float(x.mean())
        supply = np.empty(self.n)
        for a, g in enumerate(self.groups):
            supply[g] = .7 * x[g].mean() + .3 * oats[a]
        cool_cap = full * np.maximum(0., x - np.minimum(285., supply)) / 1000.
        supply = np.minimum(305., supply)
        flow = np.minimum(full, WATER_MAX * (water - supply) / np.maximum(.5, DISCHARGE_MAX - supply))
        discharge = np.minimum(DISCHARGE_MAX, supply + np.minimum(1., WATER_MAX / flow) * (water - supply))
        heat_cap = flow * np.maximum(0., discharge - x) / 1000.

        lower = self.lo + cfg.heat_margin
        upper_relax = .12 if (cfg.schedule_edges and tick >= 108 and (not cfg.precool_guard or self.t >= 288)) else cfg.cool_margin
        upper = self.hi - upper_relax
        if cfg.adaptive_margin and self.t >= 288 and occupied:
            margin = np.clip(.05 + 1.4 * self.guard_error, .07, cfg.heat_margin)
            lower = self.lo + margin
            upper = np.maximum(upper, self.hi - margin)
        if cfg.ext_aware and occupied:
            lower = self.lo + np.where(self.is_ext, lower - self.lo, np.minimum(lower - self.lo, 0.06))
        if cfg.tou_precool and occupied and self.day < 5 and 120 <= tick < 144 and outdoor > 296.0:
            upper = np.minimum(upper, self.hi - 0.35)
        lower_vec = np.broadcast_to(lower, (self.n,)).copy()
        upper_vec = np.broadcast_to(upper, (self.n,)).copy()

        lower_vec -= self.setback
        upper_vec += self.setback
        qlo, qhi = self.interval(x, outdoor, scheduled, occupied, until, lower_vec, upper_vec, heat_cap, cool_cap)

        if cfg.cooling_ramp and not occupied and until == 2 and np.any(qhi < 0.):
            # Split mechanical pre-cooling before occupancy start into two equal steps.
            state, free, gain = self.observer.inverse_load(y, tick, self.open)
            target = upper_vec + np.maximum(0., free - upper_vec) * .40
            required = np.maximum(0., free - target) / gain
            air = required / np.maximum(.5, target - 285.)
            cooling = air * np.maximum(0., x - 285.) / 1000.
            stable = (self.room_cells > 50) & (free > upper_vec) & (qhi < 0.) & (qlo <= 0.)
            qhi = np.where(stable, np.maximum(qhi, -cooling), qhi)
        recovery_floor = None
        starting = scheduled and occupied and self.open <= tick < self.open + 6
        if cfg.inverse_start and ((until == 1 and not occupied) or starting):
            # Enforce minimum morning heating power for zones below comfort lower bound at open.
            state, free, gain = self.observer.inverse_load(y, tick, self.open)
            valid = (self.room_cells > 50) & (state > 250.) & (state < 335.)
            heat = (lower_vec - free) / (1000. * gain)
            # Convert required airflow capacity back to equivalent thermal power at state x.
            heat *= np.maximum(.5, DISCHARGE_MAX - x) / np.maximum(.5, DISCHARGE_MAX - lower_vec)
            if starting:
                cold_now = valid & (y < self.lo - .5) & (state < self.lo - .5)
                recovery_floor = np.where(cold_now, np.minimum(heat, heat_cap), 0.)
            else:
                qlo = np.where(valid & (heat > 0.), np.maximum(qlo, np.minimum(heat_cap, heat)), qlo)
                if cfg.cooling_ramp:
                    cool = (upper_vec - free) / (1000. * gain)
                    cool *= np.maximum(.5, x - 285.) / np.maximum(.5, upper_vec - 285.)
                    # Retain part of the MPC cooling demand when zones cool rapidly.
                    active = valid & (cool < 0.) & (qhi < 0.) & (qlo <= 0.)
                    qhi = np.where(active, np.maximum(-cool_cap, .5 * (qhi + cool)), qhi)
                qhi = np.maximum(qlo, qhi)

        native = self.min_action.copy()
        native[self.hws] = self.water_min if cfg.adaptive_hws else self.water_max
        discrete = np.zeros(self.n_disc, dtype=np.int32)
        dampers, valves = np.zeros(self.n), np.zeros(self.n)
        # Keep non-empty zones protected when an AHU runs with minimum 10% damper floors.
        self.cold_protection[:] = self.setback == 0.
        self.last_flow.fill(0.)
        self.last_discharge[:] = x
        evening_trim = self.day < 5 and self.close - 1 <= tick <= self.close
        rem_close = self.close - tick if (self.day < 5 and 1 <= self.close - tick <= 8) else 0
        if cfg.eod_coast and occupied and rem_close > 0:
            # Estimate remaining end-of-day comfort regret if HVAC systems turn off now.
            air_f = x.copy()
            slab_f = self.slab.copy()
            coast_regret_z = np.zeros(self.n)
            for _step in range(rem_close):
                air_f = forecast(self.theta, air_f, slab_f, outdoor, 1.0, 1, self.zeros, 0) + self.bias
                slab_f = slab_f + (air_f - slab_f) / 24.
                dev = np.maximum(0., np.maximum(self.lo - air_f, air_f - self.hi) - self.setback)
                coast_regret_z += np.where(dev <= 5., dev / 5., 1. + ((dev - 5.) / 5.) ** 2)
            self._eod_coast_regret = 0.6 * coast_regret_z / self.n
        else:
            self._eod_coast_regret = None
        cooling_step = False

        for a, g in enumerate(self.groups):
            if evening_trim:
                continue
            cooling = np.any(qhi[g] < 0)
            if cooling or np.any(qlo[g] > 0):
                sats = self.supply_grid if cooling else self.heat_only
                cold = cfg.schedule_edges and not cooling and outdoor < 268.15
                is_ext_g = self.is_ext[g] if cfg.ext_aware else self.cold_protection[g]
                p_cap_step = cfg.preheat_p_cap if (cfg.max_heat_lead < 192 and not occupied and not cooling) else 2000.
                plan, values = self._solve_plant(
                    x[g], full[g], qlo[g], qhi[g], oats[a], water, sats,
                    cold, self.lo + cfg.heat_margin, c_e, c_g, p_cap=p_cap_step, is_ext=is_ext_g
                )
                if cfg.economic_dispatch and occupied:
                    plan, values = self.economic_choice(
                        g, x[g], full[g], qlo[g], qhi[g],
                        oats[a], water, cold, plan, values, lower_vec, upper_vec, c_e, c_g
                    )
                    if plan is None:
                        continue
                if recovery_floor is not None and not cooling:
                    actual = values[2] * (values[3] - x[g]) / 1000.
                    if np.any((recovery_floor[g] > 0.) & (recovery_floor[g] > actual)):
                        revised = np.where(recovery_floor[g] > 0., np.maximum(qlo[g], recovery_floor[g]), qlo[g])
                        plan, values = self._solve_plant(
                            x[g], full[g], revised, np.maximum(qhi[g], revised), oats[a],
                            water, sats, cold, self.lo + cfg.heat_margin, c_e, c_g, is_ext=is_ext_g)
                if self._eod_coast_regret is not None:
                    # Compare cumulative end-of-day coasting regret against one active step cost.
                    sat_p, pres_p, rec_p = plan
                    fl_p, wf_p, dis_p = values[2], values[1], values[3]
                    fsum_p = fl_p.sum()
                    ret_p = float(np.sum(fl_p * x[g]) / fsum_p) if fsum_p > 1e-9 else float(x[g].mean())
                    mix_p = rec_p * ret_p + (1. - rec_p) * oats[a]
                    sup_p = min(mix_p, sat_p)
                    fan_w = fsum_p / AIR * pres_p * (2. - rec_p) / 0.9
                    chill_w = fsum_p * max(mix_p - sup_p, 0.) / 3.5
                    mwf = float(np.max(wf_p)) if len(wf_p) else 0.0
                    pump_w = (float(np.sum(wf_p)) / 4.18e6) * (min(20., max(0.02, (mwf / WATER) ** 2)) * 1e5 / 0.98) if mwf > 0. else 0.
                    reh_w = float(np.maximum(0., fl_p * (dis_p - sup_p)).sum())
                    run_e_cost = c_e * (fan_w + chill_w + pump_w) + c_g * reh_w
                    if float(self._eod_coast_regret[g].sum()) < run_e_cost:
                        continue
                sat, pressure, recirc = plan
                dampers[g], valves[g], self.last_flow[g], self.last_discharge[g] = values
            elif (not cfg.storage_vent and not occupied and until <= 44 and (self.yesterday_hot or self.today_hot)
                  and oats[a] <= y[g].mean() - 3.3 and y[g].max() >= self.lo + 1.08 and y[g].min() >= self.lo + .6):
                ret = y[g].mean()
                recirc = np.clip((289. - oats[a]) / (ret - oats[a]), 0., .7) if oats[a] < 289. else 0.
                sat, pressure = 305., 200.
                dampers[g] = np.where(y[g] > self.lo + .98, 1., .1)
                self.last_flow[g] = full[g] * dampers[g] * np.sqrt(.1)
                self.last_discharge[g] = min(sat, recirc * ret + (1. - recirc) * oats[a])
            else:
                continue
            discrete[a] = 1
            native[self.sat[a]], native[self.press[a]], native[self.recirc[a]] = sat, pressure, recirc
            cooling_step |= occupied and sat < 304.

        if vent_preview is not None:
            weather, expected_occupancy = vent_preview
            # Apply a symmetric deadband around both heating and cooling night-flush bounds.
            relax = self.setback if cfg.deep_setback else self.zeros
            vent_lo, vent_hi = self.lo + .12 - relax, self.hi - .12 + relax
            mean = float(x.mean())
            for a, g in enumerate(self.groups):
                if discrete[a] or oats[a] >= x[g].max() - 1.:
                    continue
                cost_delta, fraction = ventilation_value(
                    x[g], self.slab[g], self.theta[g], self.bias[g], full[g], mean,
                    weather, expected_occupancy, vent_lo[g], vent_hi[g], c_e, c_g)
                if cost_delta < 0.:
                    discrete[a] = 1
                    native[self.sat[a]], native[self.press[a]], native[self.recirc[a]] = 305., 200., 0.
                    dampers[g] = fraction
                    self.last_flow[g] = full[g] * fraction * math.sqrt(.1)
                    self.last_discharge[g] = min(305., oats[a])
        if cfg.cooling_ramp and scheduled and occupied and tick == self.open and np.any(y > self.hi):
            self.opening_flow(y, full, oats, native, discrete, dampers, valves, tick)
        if cfg.cooling_observer and tick == self.open:
            self.start_gain = None
        if cfg.cooling_observer and scheduled and occupied and 0 <= tick - self.open <= 2:
            self.startup_balance(y, full, oats, native, discrete, dampers, valves, tick, previous_heat)
        if cfg.inverse_trim and self.sequence_active and tick > self.open + 5:
            self.trim_terminals(y, x, full, oats, water, native, discrete, dampers, valves, tick)
        self.cool_steps += int(cooling_step)
        native[self.damper] = dampers
        max_v = float(np.max(valves)) if len(valves) else 0.0
        # Size HWS differential pressure to match the largest zone reheat valve flow.
        if max_v > 0.:
            if cfg.adaptive_hws:
                head = float(np.clip((1.005 * max_v / WATER) ** 2, max(0.02, self.head_min), self.head_max))
                bleed = (self.day < 5) and (self.close - 14 <= tick < self.close) and (water > 316.0) and (max_v < 0.70 * WATER_MAX)
                if bleed:
                    native[self.hws] = self.water_min
                elif not occupied:
                    native[self.hws] = min(self.water_max, 348.0)
                elif cfg.hws_mode == 1:
                    r = max_v / WATER_MAX
                    t_target = float(np.clip(324.0 + 26.0 * r + (10.0 if outdoor < 268.15 else 0.0), 322.0, self.water_max))
                    native[self.hws] = self.water_min if water > t_target + 1.5 else t_target
                else:
                    native[self.hws] = self.water_max - 2.0
            else:
                head = float(np.clip((1.05 * max_v / WATER) ** 2, 1., 20.))
                native[self.hws] = self.water_max
            native[self.head] = head
            native[self.valve] = np.clip(valves / (WATER * np.sqrt(head)), 0., 1.)
            discrete[self.hws_disc_idx] = 1
        elif cfg.adaptive_hws:
            if not occupied and outdoor < 273.15 and until <= 12 and water < 340.0:
                native[self.hws] = min(self.water_max, 342.0)
        else:
            native[self.hws] = self.water_max

        if cfg.reconcile_heat:
            # Record issued supply states to compute realized coil heat at the next step.
            self.return_fraction = native[self.recirc]
            self.outdoor_component = (1. - self.return_fraction) * oats
            self.supply_limit = native[self.sat]
            water_flow = native[self.valve] * WATER * math.sqrt(max(0., native[self.head]))
            self.coil_fraction = np.minimum(1., water_flow / np.maximum(1.e-8, self.last_flow))
            self.coil_water = water

        if cfg.measured_margins and self.sequence_active:
            # Store prediction against the observation returning two steps later (t+2).
            power = self.last_flow * (self.last_discharge - x) / 1000.
            predicted = self.next_free + self.theta[:, 1] * power
            self.pending_forecasts[self.t % 2] = (self.t, predicted)
        self.t += 1
        # Map native setpoints onto normalized [-1, 1] environment action bounds.
        continuous = 2. * (native - self.min_action) / self.action_span - 1.
        if cfg.robust_guards:
            continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, -1., 1.)
        return {"continuous_action": continuous.astype(np.float32), "discrete_action": discrete}


AdaptiveMPCV4Policy = ZonePolicy

