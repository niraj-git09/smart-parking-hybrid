"""Multi-criteria bay allocation engine and simulation benchmark (Layer 3).

Implements Eq. (3) and Section IV-C / Table II of the paper:
    Score(s) = - w_d * d(s) + w_b * v(s) - w_p * p(s, u)
with w_d = 1.0, w_b = 40.0, w_p = 60.0.
Also implements 'first_free' and 'greedy' baselines for side-by-side comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np

VehicleType = Literal["normal", "ev", "accessible"]
AlgorithmType = Literal["multi_criteria", "greedy", "first_free"]

W_DISTANCE = 1.0
W_BALANCE = 40.0
W_PENALTY = 60.0


@dataclass
class BaySpec:
    id: int
    code: str
    section: str  # 'A', 'B', or 'C'
    distance_to_exit: float
    ev_flag: bool
    accessible_flag: bool
    status: str = "vacant"  # 'vacant' | 'occupied' | 'reserved'


@dataclass
class AllocationDecision:
    bay: Optional[BaySpec]
    score: Optional[float]
    algorithm: AlgorithmType
    vehicle_type: VehicleType
    breakdown: Dict[str, float]


def build_default_60_bays() -> List[BaySpec]:
    """Create the 60-bay lot from Section IV-C: 3 sections (A near, B mid, C far),
    4 accessible bays, and 6 EV bays.
    """
    bays: List[BaySpec] = []
    # 20 bays per section; Section A closest to exit (8-22m), B (24-38m), C (40-54m)
    accessible_ids = {1, 2, 3, 4}       # 4 accessible bays in Section A near exit
    ev_ids = {5, 6, 21, 22, 41, 42}      # 6 EV bays distributed across A, B, C

    for bay_id in range(1, 61):
        if bay_id <= 20:
            section = "A"
            local_idx = bay_id - 1
            base_dist = 8.0
        elif bay_id <= 40:
            section = "B"
            local_idx = bay_id - 21
            base_dist = 24.0
        else:
            section = "C"
            local_idx = bay_id - 41
            base_dist = 40.0

        # Two rows per section: distance grows along row
        distance = base_dist + (local_idx % 10) * 1.5 + (0.5 if local_idx >= 10 else 0.0)
        bays.append(
            BaySpec(
                id=bay_id,
                code=f"{section}-{local_idx + 1:02d}",
                section=section,
                distance_to_exit=round(distance, 1),
                ev_flag=bay_id in ev_ids,
                accessible_flag=bay_id in accessible_ids,
                status="vacant",
            )
        )
    return bays


def section_free_ratios(bays: Sequence[BaySpec]) -> Dict[str, float]:
    """Compute v(s) = fraction of free bays in each section."""
    totals: Dict[str, int] = {}
    frees: Dict[str, int] = {}
    for b in bays:
        totals[b.section] = totals.get(b.section, 0) + 1
        frees.setdefault(b.section, 0)
        if b.status == "vacant":
            frees[b.section] += 1
    return {sec: (frees[sec] / totals[sec] if totals[sec] else 0.0) for sec in totals}


def meets_hard_needs(bay: BaySpec, vehicle_type: VehicleType) -> bool:
    if vehicle_type == "ev":
        return bay.ev_flag
    if vehicle_type == "accessible":
        return bay.accessible_flag
    return True


def score_bay(
    bay: BaySpec,
    vehicle_type: VehicleType,
    sec_vacancy: Dict[str, float],
    w_d: float = W_DISTANCE,
    w_b: float = W_BALANCE,
    w_p: float = W_PENALTY,
) -> tuple[float, Dict[str, float]]:
    """Compute Eq. (3): Score(s) = -w_d * d(s) + w_b * v(s) - w_p * p(s, u)."""
    d_term = -w_d * bay.distance_to_exit
    v_s = sec_vacancy.get(bay.section, 0.0)
    b_term = w_b * v_s
    is_special = bay.ev_flag or bay.accessible_flag
    p_val = 1.0 if (vehicle_type == "normal" and is_special) else 0.0
    p_term = -w_p * p_val
    total = d_term + b_term + p_term
    return round(total, 3), {
        "distance_m": bay.distance_to_exit,
        "distance_term": round(d_term, 3),
        "section_vacancy_ratio": round(v_s, 3),
        "balance_term": round(b_term, 3),
        "special_bay_penalty_flag": p_val,
        "penalty_term": round(p_term, 3),
    }


def allocate_bay(
    bays: Sequence[BaySpec],
    vehicle_type: VehicleType = "normal",
    algorithm: AlgorithmType = "multi_criteria",
) -> AllocationDecision:
    """Select the best vacant bay according to the chosen algorithm."""
    free_bays = [b for b in bays if b.status == "vacant"]
    if not free_bays:
        return AllocationDecision(None, None, algorithm, vehicle_type, {})

    if algorithm == "first_free":
        # Lowest bay number, ignores vehicle needs (baseline)
        chosen = min(free_bays, key=lambda b: b.id)
        return AllocationDecision(chosen, float(-chosen.id), algorithm, vehicle_type, {})

    candidates = [b for b in free_bays if meets_hard_needs(b, vehicle_type)]
    if not candidates:
        return AllocationDecision(None, None, algorithm, vehicle_type, {})

    if algorithm == "greedy":
        chosen = min(candidates, key=lambda b: (b.distance_to_exit, b.id))
        return AllocationDecision(
            chosen,
            round(-chosen.distance_to_exit, 3),
            algorithm,
            vehicle_type,
            {"distance_m": chosen.distance_to_exit},
        )

    # Multi-criteria (Eq. 3)
    sec_vac = section_free_ratios(bays)
    best_bay: Optional[BaySpec] = None
    best_score = float("-inf")
    best_breakdown: Dict[str, float] = {}

    for bay in candidates:
        s_val, breakdown = score_bay(bay, vehicle_type, sec_vac)
        if s_val > best_score:
            best_score = s_val
            best_bay = bay
            best_breakdown = breakdown

    return AllocationDecision(best_bay, best_score, algorithm, vehicle_type, best_breakdown)


def run_allocation_simulation(
    n_runs: int = 20,
    arrivals_per_run: int = 400,
) -> List[Dict[str, object]]:
    """Reproduce Table II: 60 bays, 400 arrivals/run, 12% EV, 8% accessible, stay 20-49 steps."""
    algorithms: tuple[AlgorithmType, ...] = ("first_free", "greedy", "multi_criteria")
    summary: Dict[AlgorithmType, Dict[str, List[float]]] = {
        alg: {
            "walk_dist": [],
            "sec_imbalance": [],
            "special_suited_pct": [],
            "normal_in_special_pct": [],
            "rejected": [],
        }
        for alg in algorithms
    }

    for seed in range(n_runs):
        for alg in algorithms:
            rng = np.random.default_rng(1000 + seed)
            bays = build_default_60_bays()
            departure_step: Dict[int, int] = {}

            walk_dists: List[float] = []
            imbalances: List[float] = []
            special_total = 0
            special_suited = 0
            normal_total = 0
            normal_in_special = 0
            rejected = 0

            for step in range(arrivals_per_run):
                # Release departing cars
                for b in bays:
                    if b.status != "vacant" and departure_step.get(b.id, 10**9) <= step:
                        b.status = "vacant"
                        departure_step.pop(b.id, None)

                # Arrival profile: 12% EV, 8% accessible, 80% normal
                u = float(rng.random())
                if u < 0.12:
                    vtype: VehicleType = "ev"
                    special_total += 1
                elif u < 0.20:
                    vtype = "accessible"
                    special_total += 1
                else:
                    vtype = "normal"
                    normal_total += 1

                decision = allocate_bay(bays, vehicle_type=vtype, algorithm=alg)
                if decision.bay is None:
                    rejected += 1
                else:
                    chosen = decision.bay
                    chosen.status = "occupied"
                    stay = int(rng.integers(20, 50))
                    departure_step[chosen.id] = step + stay
                    walk_dists.append(chosen.distance_to_exit)

                    if vtype in ("ev", "accessible"):
                        if meets_hard_needs(chosen, vtype):
                            special_suited += 1
                    else:
                        if chosen.ev_flag or chosen.accessible_flag:
                            normal_in_special += 1

                # Track section occupancy imbalance (std dev of occupied counts across A, B, C)
                occ_counts = [
                    sum(1 for b in bays if b.section == sec and b.status != "vacant")
                    for sec in ("A", "B", "C")
                ]
                imbalances.append(float(np.std(occ_counts)))

            summary[alg]["walk_dist"].append(float(np.mean(walk_dists)))
            summary[alg]["sec_imbalance"].append(float(np.mean(imbalances)))
            summary[alg]["special_suited_pct"].append(100.0 * special_suited / max(1, special_total))
            summary[alg]["normal_in_special_pct"].append(100.0 * normal_in_special / max(1, normal_total))
            summary[alg]["rejected"].append(float(rejected))

    rows = []
    labels = {
        "first_free": "First free",
        "greedy": "Greedy",
        "multi_criteria": "Multi-criteria",
    }
    for alg in algorithms:
        m = summary[alg]
        rows.append(
            {
                "algorithm": labels[alg],
                "avg_walking_distance_m": round(float(np.mean(m["walk_dist"])), 1),
                "section_imbalance": round(float(np.mean(m["sec_imbalance"])), 2),
                "special_users_suited_pct": round(float(np.mean(m["special_suited_pct"])), 1),
                "normal_in_special_pct": round(float(np.mean(m["normal_in_special_pct"])), 1),
                "unserved_requests": round(float(np.mean(m["rejected"])), 1),
            }
        )
    return rows
