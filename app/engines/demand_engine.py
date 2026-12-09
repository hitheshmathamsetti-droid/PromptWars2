"""Deterministic camp supply demand, burn-rate countdown, and triage scoring engine."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field

from app.models.schemas import StrictSchema, SupplyItem, UrgencyLevel

LimitingResource = Literal["water", "food", "medical", "none"]

MAX_HOURS_CAP = 999.0


class SupplyBurnRates(StrictSchema):
    """Per-person 24-hour baseline consumption rates for emergency camps."""

    water_liters_per_person_day: float = Field(
        default=3.0,
        gt=0.0,
        description="Minimum drinking/hygiene water per person per 24h (liters)",
    )
    food_packs_per_person_day: float = Field(
        default=2.0,
        gt=0.0,
        description="Standard ration packs per person per 24h",
    )
    medical_kits_per_person_day: float = Field(
        default=0.15,
        gt=0.0,
        description="Baseline medical kits consumed per person per 24h",
    )
    critical_patient_medical_multiplier: float = Field(
        default=1.0,
        ge=0.0,
        description="Extra medical kits per critical patient per 24h",
    )


class CampDemandInput(StrictSchema):
    """Current population, inventory, and risk snapshot for a camp or evacuation site."""

    camp_id: str = Field(..., min_length=1, description="Camp location node ID")
    camp_name: str = Field(..., min_length=1, description="Human-readable camp name")
    rescued_headcount: int = Field(..., ge=0, description="Number of rescued people at the camp")
    critical_patients: int = Field(
        default=0,
        ge=0,
        description="Number of injured/critical patients requiring extra medical supplies",
    )
    current_water_liters: float = Field(default=0.0, ge=0.0, description="Current water stock (L)")
    current_food_packs: float = Field(default=0.0, ge=0.0, description="Current food stock (packs)")
    current_medical_kits: float = Field(
        default=0.0, ge=0.0, description="Current medical stock (kits)"
    )
    danger_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Zone danger rate (0-100) from risk engine",
    )
    target_buffer_hours: float = Field(
        default=24.0,
        gt=0.0,
        description="Planning horizon in hours for required supply quantities",
    )
    cold_chain_medical: bool = Field(
        default=True,
        description="Whether medical replenishment requires cold-chain handling",
    )


class CampDemandAssessment(StrictSchema):
    """Calculated supply requirements, burn-rate countdown, and priority triage score."""

    camp_id: str = Field(..., min_length=1)
    camp_name: str = Field(..., min_length=1)
    rescued_headcount: int = Field(..., ge=0)
    required_water_liters: float = Field(..., ge=0.0)
    required_food_packs: float = Field(..., ge=0.0)
    required_medical_kits: float = Field(..., ge=0.0)
    water_deficit_liters: float = Field(..., ge=0.0)
    food_deficit_packs: float = Field(..., ge=0.0)
    medical_deficit_kits: float = Field(..., ge=0.0)
    water_hours_remaining: float = Field(..., ge=0.0)
    food_hours_remaining: float = Field(..., ge=0.0)
    medical_hours_remaining: float = Field(..., ge=0.0)
    hours_remaining: float = Field(
        ...,
        ge=0.0,
        description="Minimum hours until the first critical resource runs out",
    )
    limiting_resource: LimitingResource = Field(
        ...,
        description="Resource with the shortest burn-rate countdown",
    )
    triage_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Priority triage score (0-100) combining danger, headcount, and hours left",
    )
    urgency: UrgencyLevel = Field(..., description="Categorical urgency tier")


def _hours_left(stock: float, hourly_burn: float) -> float:
    """Compute remaining hours of supply, capped for JSON safety when burn is zero."""
    if hourly_burn <= 0.0:
        return MAX_HOURS_CAP
    if stock <= 0.0:
        return 0.0
    return round(min(MAX_HOURS_CAP, stock / hourly_burn), 2)


def _urgency_from_triage(triage_score: float, hours_remaining: float, headcount: int) -> UrgencyLevel:
    """Map triage score and burn-rate countdown to categorical UrgencyLevel."""
    if headcount == 0:
        return "low"
    if triage_score >= 75.0 or hours_remaining <= 4.0:
        return "critical"
    if triage_score >= 50.0 or hours_remaining <= 12.0:
        return "high"
    if triage_score >= 25.0 or hours_remaining <= 24.0:
        return "medium"
    return "low"


def calculate_camp_demand(
    camp: CampDemandInput,
    rates: SupplyBurnRates | None = None,
    reference_max_headcount: int = 500,
) -> CampDemandAssessment:
    """Calculate required supplies, burn-rate hours remaining, and 0-100 triage score."""
    burn_rates = rates or SupplyBurnRates()
    horizon_days = camp.target_buffer_hours / 24.0

    water_per_hour = (camp.rescued_headcount * burn_rates.water_liters_per_person_day) / 24.0
    food_per_hour = (camp.rescued_headcount * burn_rates.food_packs_per_person_day) / 24.0
    medical_per_hour = (
        camp.rescued_headcount * burn_rates.medical_kits_per_person_day
        + camp.critical_patients * burn_rates.critical_patient_medical_multiplier
    ) / 24.0

    required_water = round(
        camp.rescued_headcount * burn_rates.water_liters_per_person_day * horizon_days, 2
    )
    required_food = round(
        camp.rescued_headcount * burn_rates.food_packs_per_person_day * horizon_days, 2
    )
    required_medical = round(
        (
            camp.rescued_headcount * burn_rates.medical_kits_per_person_day
            + camp.critical_patients * burn_rates.critical_patient_medical_multiplier
        )
        * horizon_days,
        2,
    )

    water_deficit = round(max(0.0, required_water - camp.current_water_liters), 2)
    food_deficit = round(max(0.0, required_food - camp.current_food_packs), 2)
    medical_deficit = round(max(0.0, required_medical - camp.current_medical_kits), 2)

    water_hours = _hours_left(camp.current_water_liters, water_per_hour)
    food_hours = _hours_left(camp.current_food_packs, food_per_hour)
    medical_hours = _hours_left(camp.current_medical_kits, medical_per_hour)

    if camp.rescued_headcount == 0 and camp.critical_patients == 0:
        hours_remaining = MAX_HOURS_CAP
        limiting_resource: LimitingResource = "none"
    else:
        candidates: dict[LimitingResource, float] = {}
        if water_per_hour > 0.0:
            candidates["water"] = water_hours
        if food_per_hour > 0.0:
            candidates["food"] = food_hours
        if medical_per_hour > 0.0:
            candidates["medical"] = medical_hours
        limiting_resource = min(candidates, key=lambda key: candidates[key])
        hours_remaining = candidates[limiting_resource]

    # Priority triage score (0-100):
    # - 45% burn-rate urgency: exponential decay with 12h half-scale
    # - 35% danger rate: direct 0-100 zone severity
    # - 20% headcount impact: log-scaled against reference_max_headcount
    if camp.rescued_headcount == 0 and camp.critical_patients == 0:
        burn_urgency = 0.0
    else:
        burn_urgency = 100.0 * math.exp(-hours_remaining / 12.0)

    headcount_scale = max(1, reference_max_headcount)
    headcount_component = 100.0 * min(
        1.0, math.log1p(camp.rescued_headcount) / math.log1p(headcount_scale)
    )
    triage_score = round(
        min(
            100.0,
            max(
                0.0,
                0.45 * burn_urgency + 0.35 * camp.danger_rate + 0.20 * headcount_component,
            ),
        ),
        2,
    )

    urgency = _urgency_from_triage(triage_score, hours_remaining, camp.rescued_headcount)

    return CampDemandAssessment(
        camp_id=camp.camp_id,
        camp_name=camp.camp_name,
        rescued_headcount=camp.rescued_headcount,
        required_water_liters=required_water,
        required_food_packs=required_food,
        required_medical_kits=required_medical,
        water_deficit_liters=water_deficit,
        food_deficit_packs=food_deficit,
        medical_deficit_kits=medical_deficit,
        water_hours_remaining=water_hours,
        food_hours_remaining=food_hours,
        medical_hours_remaining=medical_hours,
        hours_remaining=hours_remaining,
        limiting_resource=limiting_resource,
        triage_score=triage_score,
        urgency=urgency,
    )


def rank_camps_by_triage(
    camps: list[CampDemandInput],
    rates: SupplyBurnRates | None = None,
    reference_max_headcount: int = 500,
) -> list[CampDemandAssessment]:
    """Assess and sort camps from highest priority triage score to lowest."""
    assessments = [
        calculate_camp_demand(camp, rates=rates, reference_max_headcount=reference_max_headcount)
        for camp in camps
    ]
    return sorted(
        assessments,
        key=lambda item: (-item.triage_score, item.hours_remaining, -item.rescued_headcount),
    )


def deficits_to_supply_items(
    assessment: CampDemandAssessment,
    cold_chain_medical: bool = True,
) -> list[SupplyItem]:
    """Convert non-zero camp supply deficits into SupplyItem models for dispatch orders."""
    items: list[SupplyItem] = []
    if assessment.water_deficit_liters > 0:
        items.append(
            SupplyItem(
                id=f"{assessment.camp_id}-water",
                name="Drinking Water",
                category="water",
                quantity=math.ceil(assessment.water_deficit_liters),
                unit="liters",
                ready_to_deliver=True,
                cold_chain=False,
                urgency=assessment.urgency,
                unit_weight_kg=1.0,
            )
        )
    if assessment.food_deficit_packs > 0:
        items.append(
            SupplyItem(
                id=f"{assessment.camp_id}-food",
                name="Emergency Ration Packs",
                category="food",
                quantity=math.ceil(assessment.food_deficit_packs),
                unit="packs",
                ready_to_deliver=True,
                cold_chain=False,
                urgency=assessment.urgency,
                unit_weight_kg=0.8,
            )
        )
    if assessment.medical_deficit_kits > 0:
        items.append(
            SupplyItem(
                id=f"{assessment.camp_id}-medical",
                name="Emergency Medical Kits",
                category="medical",
                quantity=math.ceil(assessment.medical_deficit_kits),
                unit="kits",
                ready_to_deliver=True,
                cold_chain=cold_chain_medical,
                urgency=assessment.urgency,
                unit_weight_kg=2.5,
            )
        )
    return items
