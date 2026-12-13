"""Per-zone adaptive HVAC control v3 (30-min sequence MPC & terminal allocation)."""
import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit
from scipy import ndimage



# Giá điện và hệ số phát thải theo giờ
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


@dataclass(frozen=True)
class Settings:
    heat_margin: float = 0.283
    cool_margin: float = 0.260
    recovery_qp: bool = False
    storage_vent: bool = False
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
        if self.economic_dispatch and not self.coupled:
            raise ValueError("Economic dispatch requires the coupled horizon forecast")


# Nhiệt độ tính bằng K, công suất cấp cho phòng tính bằng kW.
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

V3_AIR_MPC_SETTINGS = VARIANTS["v3_air_mpc"]


@njit
def forecast(theta, air, slab, outdoor, schedule, steps, heat, delay):
    """Dự báo nhiệt độ các phòng khi nhiệt độ ngoài trời giữ nguyên."""
    air = air.copy()
    slab = slab.copy()
    for t in range(steps):
        mean = np.mean(air)
        for z in range(len(air)):
            a, b, c, d, e, f = theta[z]
            x = air[z]
            air[z] = x + a*(outdoor-x) + c*(slab[z]-x) + d*(mean-x) + e*schedule + f
            if t >= delay:
                air[z] += b*heat[z]
            slab[z] += (air[z] - slab[z])/24.
    return air


@njit
def plant_choice_orig(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo):
    """Tìm nhiệt độ và áp suất gió cấp cho một cụm phòng."""
    ret = np.mean(x)
    best = np.inf
    best_values = np.zeros((4, len(x)))
    best_plant = (305., 200., 0.7)
    for sat in setpoints:
        recirc = 0.7
        if outside < ret-1. and np.min(upper) < 0.:
            recirc = min(0.7, max(0., (sat-outside)/(ret-outside)))
        mix = recirc*ret + (1.-recirc)*outside
        supply = min(sat, mix)
        kink = WATER_MAX * max(0., water-supply)/max(DISCHARGE_MAX-supply, 0.5)
        want = np.zeros(len(x))
        for z in range(len(x)):
            if upper[z] < 0 and x[z] > supply+0.2:
                want[z] = min(full[z], -1000.*upper[z]/(x[z]-supply))
            elif lower[z] > 0:
                want[z] = min(full[z], 1000.*lower[z]/max(DISCHARGE_MAX-x[z], 0.5), kink)
        pressure = max(200., min(2000., 2000.*np.max(want/full)**2))
        available = full*np.sqrt(pressure/2000.)
        damper = np.minimum(1., np.maximum(0.1, want/available))
        flow = available*damper
        requested = np.minimum(DISCHARGE_MAX, x + 1000.*lower/flow)
        if cold_bleed:
            for z in range(len(x)):
                if damper[z] <= 0.100001:
                    requested[z] = max(requested[z], band_lo + 0.5)
        water_flow = np.minimum(WATER_MAX, flow*np.clip((requested-supply)/max(0.01, water-supply), 0., 1.))
        discharge = supply + np.minimum(1., water_flow/flow)*(water-supply)
        reheat = np.maximum(0., flow*(discharge-supply))
        delivered = flow*(discharge-x)/1000.
        volume = np.sum(flow)/AIR
        cost = 2.*volume*(pressure*(2.-recirc)/0.9 + AIR*max(0.,mix-supply)/3.5)
        cost += np.sum(reheat) + 1e6*np.sum(np.maximum(0.,delivered-upper))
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
    """Tính thêm điện bơm và giới hạn áp suất của quạt."""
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
            # Tính lại nhiệt độ gió hồi theo lưu lượng thực tế của từng phòng.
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
    """Thử ba đoạn 5, 10 và 15 phút rồi trả về lệnh đầu tiên."""
    n_actions, n_rooms = flow.shape
    best_cost = np.inf
    best_first = 0
    for first in range(n_actions):
        for middle in range(n_actions):
            for last in range(n_actions):
                room = x.copy()
                mass = slab.copy()
                cost = 0.
                weight = 1.
                for t in range(6):
                    action = first if t == 0 else (middle if t < 3 else last)
                    mean = building_mean + np.sum(room - x) / building_rooms
                    discomfort = 0.
                    for z in range(n_rooms):
                        a, b, c, d, e, f = theta[z]
                        current = room[z]
                        heat = flow[action, z] * (outlet[action, z] - current) / 1000.
                        room[z] += (a * (outdoor - current) + b * heat + c * (mass[z] - current)
                                    + d * (mean - current) + e * scheduled + f + bias[z])
                        mass[z] += (room[z] - mass[z]) / 24.
                        gap = max(0., lo[z] - room[z], room[z] - hi[z])
                        discomfort += gap / 5. if gap <= 5. else 1. + ((gap - 5.) / 5.)**2
                    cost += weight * (energy[action] + comfort_weight * discomfort)
                    if cost >= best_cost:
                        break
                    weight *= .93
                if cost < best_cost:
                    best_cost = cost
                    best_first = first
    return best_first


@njit
def allocate_rooms(x, full, baseline, gain, lo, hi, supply, mixed, water,
                   pressure, recirc, c_e, c_g, w_comfort):
    """Tính lượng gió và nước nóng cần cho từng phòng."""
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
        # Thử mức nhiệt vừa đủ chạm từng biên và hai mức gia nhiệt nhỏ nhất, lớn nhất.
        for k in range(2*h + 3):
            if k < 2*h:
                step = k // 2
                bound = lo[z] if k % 2 == 0 else hi[z]
                q = 1000. * (bound - baseline[step,z]) / gain[step,z]
            elif k == 2*h:
                q = 0.
            elif k == 2*h+1:
                q = floor*passive
            else:
                q = cap*passive
            for source in range(2):
                slope = hot if source == 0 else passive
                flow = floor
                if abs(slope) > .01 and q/slope > floor:
                    flow = min(cap, q/slope)
                if source == 0 and passive < 0. and discharge_limit > supply:
                    kink = WATER_MAX*lift/(discharge_limit-supply)
                    flow = max(floor,min(flow,kink))
                coil = max(0., min(q-flow*passive, WATER_MAX*lift, flow*(discharge_limit-supply)))
                power = (flow*passive + coil) / 1000.
                cost = air_price*flow + c_g*coil
                for t in range(h):
                    y = baseline[t,z] + gain[t,z]*power
                    gap = max(0., lo[z]-y, y-hi[z])
                    cost += w_comfort/h * (gap/5. if gap<=5. else 1.+((gap-5.)/5.)**2)
                if cost < best:
                    best = cost
                    values[0,z] = flow / cap
                    values[1,z] = coil / max(.001,lift)
                    values[2,z] = flow
                    values[3,z] = supply + coil/flow
        total_cost += best
        max_head = max(max_head,(values[1,z]/WATER)**2)
        sum_wf += values[1,z]
    total_cost += c_e * sum_wf/4.18e6 * min(20.,max(.02,max_head))*1.e5/.98
    return total_cost, values


@njit
def economic_terminals(x, slab, theta, bias, outdoor, mean, full, lo, hi, water,
                       planned_pressure, planned_sat, planned_recirc, c_e, c_g, w_comfort):
    """Chọn thông số chung của cụm sau khi chia gió cho từng phòng."""
    rooms=len(x)
    h=4
    free=np.empty((h,rooms))
    gain=np.empty((h,rooms))
    for z in range(rooms):
        base=x[z]
        mass=slab[z]
        response=0.
        mass_response=0.
        a,b,c,d,e,f=theta[z]
        for t in range(h):
            base += a*(outdoor-base)+c*(mass-base)+d*(mean-base)+e+f+bias[z]
            response += b-(a+c+d)*response+c*mass_response
            mass += (base-mass)/24.
            mass_response += (response-mass_response)/24.
            free[t,z],gain[t,z]=base,max(.0001,response)
    ret_mean=np.mean(x)
    best=np.inf
    choice=(planned_sat,planned_pressure,planned_recirc)
    best_values=np.zeros((4,rooms))
    pressures=(200., max(200.,planned_pressure*.5), planned_pressure)
    for pi in range(3):
        pressure=pressures[pi]
        if pi>0 and pressure==pressures[pi-1]:
            continue
        for si,sat in enumerate((planned_sat,305.,285.)):
            if si and sat==planned_sat:
                continue
            for ri,recirc in enumerate((planned_recirc,.7)):
                if ri and recirc==planned_recirc:
                    continue
                mixed=recirc*ret_mean+(1.-recirc)*outdoor
                _,v=allocate_rooms(x,full,free,gain,lo,hi,min(sat,mixed),mixed,water,
                                   pressure,recirc,c_e,c_g,w_comfort)
                mixed=recirc*np.dot(v[2],x)/v[2].sum()+(1.-recirc)*outdoor
                cost,v=allocate_rooms(x,full,free,gain,lo,hi,min(sat,mixed),mixed,water,
                                      pressure,recirc,c_e,c_g,w_comfort)
                if cost<best:
                    best=cost
                    choice=(sat,pressure,recirc)
                    best_values=v
    # Tính lại nhiệt cấp theo lưu lượng vừa chọn.
    sat,pressure,recirc=choice
    supply=min(sat,recirc*np.dot(best_values[2],x)/best_values[2].sum()+(1.-recirc)*outdoor)
    for z in range(rooms):
        ratio=min(1.,best_values[1,z]/best_values[2,z])
        reheat=max(0.,min(DISCHARGE_MAX-supply,ratio*(water-supply)))
        best_values[3,z]=supply+reheat
    return choice,best_values


@njit
def opening_cooling(x, slab, theta, bias, outside, upper, capacity, steps):
    """Tính công suất làm mát ở bước đầu để phòng kịp mát lúc mở cửa."""
    air = x.copy()
    mass = slab.copy()
    for t in range(steps):
        mean = air.mean()
        for z in range(len(x)):
            a, _, c, d, _, f = theta[z]
            air[z] += a*(outside-air[z]) + c*(mass[z]-air[z]) + d*(mean-air[z]) + f
            air[z] += bias[z] * .85**t
            mass[z] += (air[z]-mass[z])/24.

    upper_power = np.full(len(x), np.inf)
    weights = np.empty(steps)
    for z in range(len(x)):
        demand = air[z] - upper[z]
        available = .90 * capacity[z]
        if demand <= 0. or available < .0001:
            continue

        # weights[t] cho biết 1 kW làm mát ở bước t giúp giảm bao nhiêu K lúc mở cửa.
        a, b, c, d, _, _ = theta[z]
        air_adjoint, mass_adjoint = 1., 0.
        for t in range(steps-1, -1, -1):
            joint = air_adjoint + mass_adjoint / 24.
            weights[t] = max(1.e-8, b * joint)
            air_adjoint, mass_adjoint = joint*(1.-a-c-d), joint*c + mass_adjoint*(23./24.)

        # Dùng chia đôi để tìm mức làm mát vừa đủ, có tính phạt khi tải cao.
        peak_price = 1.25
        if demand >= available*weights.sum():
            first = available
        else:
            low, high = 0., (1.+peak_price)/weights.min()
            for _ in range(22):
                price = .5*(low+high)
                delivered = 0.
                for t in range(steps):
                    fraction = min(1., max(0., (price*weights[t]-1.)/peak_price))
                    delivered += weights[t]*available*fraction
                if delivered < demand:
                    low = price
                else:
                    high = price
            first = available * min(1., max(0., (high*weights[0]-1.)/peak_price))
        if first > .01:
            upper_power[z] = -first
    return upper_power


@njit
def ventilation_value(x, mass, theta, bias, full, mean, weather, occupied, lo, hi, c_e, c_g):
    """So sánh chi phí khi lấy gió ngoài trong 15 phút với khi tắt quạt."""
    dampers = np.zeros(len(x))
    total = 0.
    for z in range(len(x)):
        a, b, c, d, e, f = theta[z]
        costs = np.zeros(3)
        for j in range(3):
            air, slab = x[z], mass[z]
            fraction = 0. if j==0 else (.1 if j==1 else 1.)
            flow = full[z] * math.sqrt(.1) * fraction
            for t in range(len(weather)):
                outdoor = weather[t]
                y = air + a*(outdoor-air) + c*(slab-air) + d*(mean-air) + e*occupied[t] + f
                if t<12:
                    y += bias[z] * .85**t
                if t<3:
                    y += b * flow*(outdoor-air)/1000.
                    costs[j] += c_e*flow/AIR*200.*2./.9
                if occupied[t]:
                    # Tính cả phần sưởi hoặc làm mát cần bù sau đó.
                    heat = max(0., lo-y) / b
                    cool = max(0., y-hi) / b
                    mix = .7*air+.3*outdoor
                    cold_lift = max(1., air-285.)
                    bought_cold = c_e*(.30+max(0.,mix-285.))/(3.5*cold_lift)
                    if outdoor<air-1.:
                        bought_cold = min(bought_cold, c_e*400./(.9*AIR*(air-outdoor)))
                    costs[j] += 1000.*(heat*c_g + cool*bought_cold)
                    y += b*(heat-cool)
                air = y
                slab += (air-slab)/24.
        j = 2 if costs[2]<costs[1] else 1
        dampers[z] = 1. if j==2 else .1
        total += costs[j]-costs[0]
    return total, dampers


class ZonePolicy:
    def __init__(self, building_meta_data, action_spec, config=None):
        m = building_meta_data
        self.cfg = config or V3_AIR_MPC_SETTINGS
        self.lo, self.hi = map(float, m["comfort_temp_window"])
        self.open = round(12 * m["morning_start_hour"])
        self.close = round(12 * m["evening_start_hour"])
        self.index = {s: i for i, s in enumerate(m["observation_field_names"])}
        self.norm = m["observation_normalization_metadata"]
        self.n_cont = int(m["n_continuous_action"])
        self.n_disc = int(m["n_discrete_action"])
        number = lambda s: int(s.rsplit("_", 1)[1])
        ahus = sorted(m["ahu_zone_assignments"], key=number)
        self.k = len(ahus)
        zones = []
        self.groups = []
        for ahu in ahus:
            start = len(zones)
            zones.extend(sorted((number(s) for s in m["ahu_zone_assignments"][ahu]), key=int))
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

        self.theta = np.tile([.018, .115, .31, .05, .3, .08], (self.n, 1))
        self.P = np.tile(np.diag([1e-5, 1e-3, 1e-3, 1e-3, 1e-2, 1e-3]), (self.n, 1, 1))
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
        self.ones_ext = np.ones(self.n, dtype=bool)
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
        self.ones = np.ones(self.n)
        self.zeros = np.zeros(self.n)
        self.start_heat = np.zeros(self.n, bool)
        self.start_cool = np.zeros(self.n, bool)
        self.day = None
        self.yesterday_hot = self.today_hot = False
        self.cool_steps = 0
        self.weather_history = np.full(288, np.nan)
        self.vent_horizon = np.arange(60)
        self.seen_today = self.holiday = self.left = False
        self.max_occupants = 0.
        self.late_arrival = False
        self.supply_grid = np.arange(285., 306., 1.) if self.cfg.dense_supply else np.arange(285., 294., 2.)
        self.heat_only = np.array([305.])

    def decode(self, value, field):
        stats = self.norm.get(field)
        if stats is None:
            return value
        return value * stats["sample_std"] + stats["sample_mean"]

    def regret_rates(self, tick, day):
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
        return tick, scheduled, occupied, until

    def features(self, y, slab, outdoor, scheduled):
        heat = self.last_flow * (self.last_discharge - y) / 1000.
        return np.column_stack((outdoor - y, heat, slab - y, y.mean() - y,
                                self.ones * scheduled, self.ones))

    def estimate(self, y, outdoor, scheduled, near):
        if self.prev_y is None:
            valid = self.room_cells > 50
            scale = 1. - .65 * np.clip((outdoor - 278.) / 15., 0., 1.)
            self.theta[valid, 0] = np.clip(1.1 * self.exterior[valid] / self.room_cells[valid], 0., .05)
            self.theta[valid, 1] = np.clip(scale * 1000. / self.room_cells[valid], .01, .5)
            self.slab = y.copy()
        if self.history_phi is not None:
            # Dữ liệu lưu ở bước trước đã tính đến độ trễ của cảm biến.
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
        cfg = self.cfg
        qlo = np.full(self.n, -np.inf)
        qhi = np.full(self.n, np.inf)
        if occupied or until <= 2:
            # So sánh hai lần dự báo với công suất 0 kW và 1 kW.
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
            qlo = np.maximum(qlo, np.where(x < lower - 8.5, heat_cap, -np.inf))
        if cfg.recovery_qp and not occupied and 2 < until <= 48 and np.any(x > self.lo + .8):
            # Bỏ qua các phòng đang cần sưởi.
            cooling = opening_cooling(x, self.slab, self.theta, self.bias, outdoor,
                                      upper, cool_cap, until)
            qhi = np.where(qlo > 0., np.inf, cooling)
        qlo = np.minimum(qlo, heat_cap)
        return qlo, np.maximum(qlo, np.maximum(qhi, -cool_cap))

    def _solve_plant(self, x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo, c_e, c_g, p_cap=2000., is_ext=None):
        if self.cfg.exact_physics:
            ext_arr = self.ones_ext[:len(x)] if is_ext is None else is_ext
            return plant_choice_v2(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo, c_e, c_g, p_cap, ext_arr)
        return plant_choice_orig(x, full, lower, upper, outside, water, setpoints, cold_bleed, band_lo)

    def dispatch_cost(self, g, x, outside, plan, flow, water_flow, discharge, margin, c_e, c_g):
        """Ước tính chi phí vận hành và mức phạt khi nhiệt độ vượt giới hạn."""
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
        """So sánh chạy đủ tải, giảm tải, giới hạn áp suất và tắt máy."""
        cfg = self.cfg
        is_ext_g = self.is_ext[g] if cfg.ext_aware else self.ones_ext[g]
        margin = cfg.margin_scale * np.clip(.035 + .8 * self.error_scale[g], .05, .20)
        if self.sequence_active:
            return self.sequence_choice(g, x, full, qlo, qhi, outside, water, cold, plan, values,
                                        lower, upper, margin, c_e, c_g)
        best = self.dispatch_cost(g, x, outside, plan, values[2], values[1], values[3], margin, c_e, c_g)
        candidates = []
        if cfg.multi_economic:
            fg = self.forecast_gain[g]
            band_qlo = qlo - (lower[g] - self.lo) / fg
            band_qhi = qhi + (self.hi - upper[g]) / fg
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
        options = [(None, None), (plan, values)]
        gain = self.forecast_gain[g]
        raw_lo = qlo - (lower[g] - self.lo) / gain
        raw_hi = qhi + (self.hi - upper[g]) / gain
        requests = [(raw_lo, raw_hi, 2000.)]
        if plan[1] > 210.:
            requests.append((qlo, qhi, max(200., 0.45 * plan[1])))
        # Thử thêm lệnh có thể đưa phòng về khoảng cho phép sau một bước.
        instant_gain = self.theta[g, 1]
        requests.append(((lower[g] - self.next_free[g]) / instant_gain,
                         (upper[g] - self.next_free[g]) / instant_gain, 2000.))
        for lo, hi, limit in requests:
            if np.any(lo > 0.) or np.any(hi < 0.):
                sats = self.supply_grid if np.any(hi < 0.) else self.heat_only
                options.append(self._solve_plant(x, full, lo, hi, outside, water, sats, cold,
                                                 self.lo + self.cfg.heat_margin, c_e, c_g, p_cap=limit))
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
            head = np.clip((wf.max() / WATER)**2, .02, 20.)
            pump = wf.sum() / 4.18e6 * head * 1.e5 / .98
            energy[i] = c_e * (fan + chiller + pump) + c_g * np.maximum(0., air * (discharge - supply)).sum()
        best = choose_sequence(x, self.slab[g], self.theta[g], self.bias[g], outside, self.building_mean,
                               self.n, 1., self.lo + margin, self.hi - margin, flows, outlets, energy,
                               self.cfg.w_comf * .6 / self.n)
        return options[best]


    def get_action(self, obs):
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

        tick, scheduled, occupied, until = self.schedule(obs, outdoor)
        c_e, c_g = self.regret_rates(tick, self.day if self.day is not None else 0)
        x = self.estimate(y, outdoor, scheduled, occupied or until <= 24)
        vent_preview = None
        if cfg.storage_vent and (scheduled or until <= len(self.vent_horizon)) and outdoor < x.max() - 1.:
            horizon = tick + self.vent_horizon
            indices = horizon % 288
            previous = self.weather_history[indices]
            yesterday_now = self.weather_history[tick]
            anomaly = outdoor - yesterday_now if np.isfinite(yesterday_now) else 0.
            predicted = np.where(np.isfinite(previous), previous + anomaly*np.exp(-self.vent_horizon/72.), outdoor)
            predicted[0] = outdoor
            work = ((self.day+horizon//288)%7<5) & (indices>=self.open) & (indices<self.close)
            if self.holiday or self.left:
                work[horizon<288] = False
            if np.any(work):
                vent_preview = (predicted, work)
        self.weather_history[tick] = outdoor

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
            margin = np.clip(.05 + 1.4 * self.error_scale, .07, cfg.heat_margin)
            lower = self.lo + margin
            upper = np.maximum(upper, self.hi - margin)
        if cfg.ext_aware and occupied:
            lower = self.lo + np.where(self.is_ext, lower - self.lo, np.minimum(lower - self.lo, 0.06))
        if cfg.tou_precool and occupied and self.day < 5 and 120 <= tick < 144 and outdoor > 296.0:
            upper = np.minimum(upper, self.hi - 0.35)
        lower_vec = np.broadcast_to(lower, (self.n,)).copy()
        upper_vec = np.broadcast_to(upper, (self.n,)).copy()

        qlo, qhi = self.interval(x, outdoor, scheduled, occupied, until, lower_vec, upper_vec, heat_cap, cool_cap)

        native = self.min_action.copy()
        native[self.hws] = self.water_min if cfg.adaptive_hws else self.water_max
        discrete = np.zeros(self.n_disc, dtype=np.int32)
        dampers, valves = np.zeros(self.n), np.zeros(self.n)
        self.last_flow.fill(0.)
        self.last_discharge[:] = x
        evening_trim = self.day < 5 and self.close - 1 <= tick <= self.close
        rem_close = self.close - tick if (self.day < 5 and 1 <= self.close - tick <= 8) else 0
        eod_coast_groups = None
        if cfg.eod_coast and occupied and rem_close > 0:
            # Ước tính mức phạt đến cuối ca nếu tắt máy ngay.
            eod_coast_groups = np.zeros(self.k, dtype=bool)
            air_f = x.copy()
            slab_f = self.slab.copy()
            coast_regret_z = np.zeros(self.n)
            for _step in range(rem_close):
                air_f = forecast(self.theta, air_f, slab_f, outdoor, 1.0, 1, self.zeros, 0) + self.bias
                slab_f = slab_f + (air_f - slab_f) / 24.
                dev = np.maximum(0., np.maximum(self.lo - air_f, air_f - self.hi))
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
                is_ext_g = self.is_ext[g] if cfg.ext_aware else self.ones_ext[g]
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
                if self._eod_coast_regret is not None:
                    # So với chi phí chạy thêm một bước.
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
            mean = float(x.mean())
            for a, g in enumerate(self.groups):
                if discrete[a] or oats[a] >= x[g].max()-1.:
                    continue
                cost_delta, fraction = ventilation_value(
                    x[g], self.slab[g], self.theta[g], self.bias[g], full[g], mean,
                    weather, expected_occupancy, self.lo+.12, self.hi-.12, c_e, c_g)
                if cost_delta < 0.:
                    discrete[a] = 1
                    native[self.sat[a]], native[self.press[a]], native[self.recirc[a]] = 305., 200., 0.
                    dampers[g] = fraction
                    self.last_flow[g] = full[g] * fraction * math.sqrt(.1)
                    self.last_discharge[g] = min(305., oats[a])
        self.cool_steps += int(cooling_step)
        native[self.damper] = dampers
        max_v = float(np.max(valves)) if len(valves) else 0.0
        # Van cần nhiều nước nhất quyết định áp suất bơm.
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

        self.t += 1
        # Đưa các lệnh liên tục về đoạn [-1, 1].
        continuous = 2. * (native - self.min_action) / self.action_span - 1.
        if cfg.robust_guards:
            continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, -1., 1.)
        return {"continuous_action": continuous.astype(np.float32), "discrete_action": discrete}

AdaptiveMPCV3Policy = ZonePolicy
