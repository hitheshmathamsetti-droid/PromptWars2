"""Inventory & demand AI agent supporting ready hubs and multi-supplier split fulfillment."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from uuid import uuid4

from pydantic import Field

from app.agents.base import GeminiAgentClient, build_log_entry
from app.engines.demand_engine import (
    CampDemandAssessment,
    CampDemandInput,
    SupplyBurnRates,
    rank_camps_by_triage,
)
from app.engines.risk_engine import haversine_km
from app.models.schemas import (
    AgentLogEntry,
    LocationNode,
    LocationNodeType,
    ReliefOrder,
    StrictSchema,
    SupplyItem,
    UrgencyLevel,
)

INVENTORY_SYSTEM_INSTRUCTION = (
    "You are the Inventory & Demand Agent for disaster relief.\n"
    "Given a camp's rescued headcount, current stock, daily burn rates "
    "(water: 3L/person/day, food: 2 packs/person/day, medical kits: 1 per 20 people), "
    "and regional supplier inventories (separating total_stock from ready_to_deliver), do three things:\n\n"
    "1. Calculate hours_remaining before stockout for each item.\n\n"
    "2. Assign a priority_score (1-100) based on urgency and headcount.\n\n"
    "3. Allocate stock from ready_to_deliver hubs first—splitting across multiple "
    "suppliers if one lacks enough quantity.\n"
    "Return ONLY valid JSON with: camp_id, hours_remaining, priority_score, "
    "allocations (list of {supplier_id, item, qty}), and shortage_alert (boolean)."
)


class InventoryAllocationItem(StrictSchema):
    """Supplier allocation item inside InventoryLLMOutput."""

    supplier_id: str = Field(..., min_length=1)
    item: str = Field(..., min_length=1)
    qty: int = Field(..., ge=0)


class InventoryLLMOutput(StrictSchema):
    """Exact Interactions API structured JSON output for InventoryAgent."""

    camp_id: str = Field(..., min_length=1)
    hours_remaining: float = Field(..., ge=0.0)
    priority_score: int = Field(..., ge=1, le=100)
    allocations: list[InventoryAllocationItem] = Field(default_factory=list)
    shortage_alert: bool


class SupplierAllocation(StrictSchema):
    """Single item allocation from a warehouse or ready_hub toward a camp."""

    origin_node_id: str = Field(..., min_length=1)
    origin_node_type: LocationNodeType
    destination_node_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    item_name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    allocated_quantity: int = Field(..., gt=0)
    cold_chain: bool
    urgency: UrgencyLevel
    distance_km: float = Field(..., ge=0.0)


class CampFulfillmentSummary(StrictSchema):
    """Summary of matched allocations and any remaining shortfalls for a camp."""

    camp_id: str = Field(..., min_length=1)
    camp_name: str = Field(..., min_length=1)
    triage_score: float = Field(..., ge=0.0, le=100.0)
    fully_fulfilled: bool
    split_across_suppliers: bool
    unfulfilled_categories: dict[str, int] = Field(default_factory=dict)
    allocations: list[SupplierAllocation] = Field(default_factory=list)


class InventoryMatchDecision(StrictSchema):
    """Summary decision produced by InventoryAgent."""

    prioritized_camp_ids: list[str] = Field(default_factory=list)
    split_order_strategy_notes: list[str] = Field(default_factory=list)
    restock_alerts: list[str] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)


class InventoryPlanResult(StrictSchema):
    """Complete inventory matching result including generated ReliefOrders."""

    camp_assessments: list[CampDemandAssessment]
    fulfillments: list[CampFulfillmentSummary]
    relief_orders: list[ReliefOrder]
    remaining_inventory: list[SupplyItem]
    llm_output: InventoryLLMOutput
    decision: InventoryMatchDecision
    used_fallback: bool
    fallback_reason: str | None = None
    log_entry: AgentLogEntry


class InventoryAgent:
    """Matches camp demand to regional warehouses and ready_to_deliver hubs with partial splits."""

    name = "InventoryMatchingAgent"

    def __init__(self, llm_client: GeminiAgentClient | None = None) -> None:
        self.llm_client = llm_client or GeminiAgentClient()

    def run(
        self,
        camps: list[CampDemandInput],
        nodes: list[LocationNode],
        inventory: list[SupplyItem],
        rates: SupplyBurnRates | None = None,
    ) -> InventoryPlanResult:
        """Rank camps by triage, split-fulfill across suppliers/ready hubs, and create orders."""
        ranked_assessments = rank_camps_by_triage(camps, rates=rates)
        camp_lookup = {c.camp_id: c for c in camps}
        node_lookup = {n.id: n for n in nodes}

        stock_pool = [item.model_copy(deep=True) for item in inventory]
        fulfillments: list[CampFulfillmentSummary] = []
        relief_orders: list[ReliefOrder] = []

        for assessment in ranked_assessments:
            camp_input = camp_lookup[assessment.camp_id]
            dest_node = node_lookup.get(assessment.camp_id)
            needed_by_category = {
                "water": math.ceil(assessment.water_deficit_liters),
                "food": math.ceil(assessment.food_deficit_packs),
                "medical": math.ceil(assessment.medical_deficit_kits),
            }

            allocations: list[SupplierAllocation] = []
            unfulfilled: dict[str, int] = {}

            for category, needed_qty in needed_by_category.items():
                if needed_qty <= 0:
                    continue
                remaining_qty = needed_qty

                candidates = self._rank_supplier_items(
                    stock_pool=stock_pool,
                    category=category,
                    dest_node=dest_node,
                    node_lookup=node_lookup,
                )

                for stock_item, origin_node, dist_km in candidates:
                    if remaining_qty <= 0:
                        break
                    if stock_item.quantity <= 0:
                        continue

                    take_qty = min(remaining_qty, stock_item.quantity)
                    stock_item.quantity -= take_qty
                    remaining_qty -= take_qty

                    cold_chain = stock_item.cold_chain or (
                        category == "medical" and camp_input.cold_chain_medical
                    )
                    allocations.append(
                        SupplierAllocation(
                            origin_node_id=origin_node.id,
                            origin_node_type=origin_node.node_type,
                            destination_node_id=assessment.camp_id,
                            item_id=stock_item.id,
                            item_name=stock_item.name,
                            category=category,
                            allocated_quantity=take_qty,
                            cold_chain=cold_chain,
                            urgency=assessment.urgency,
                            distance_km=round(dist_km, 2),
                        )
                    )

                if remaining_qty > 0:
                    unfulfilled[category] = remaining_qty

            distinct_origins = {alloc.origin_node_id for alloc in allocations}
            split_across = len(distinct_origins) > 1
            fully_fulfilled = len(unfulfilled) == 0

            fulfillments.append(
                CampFulfillmentSummary(
                    camp_id=assessment.camp_id,
                    camp_name=assessment.camp_name,
                    triage_score=assessment.triage_score,
                    fully_fulfilled=fully_fulfilled,
                    split_across_suppliers=split_across,
                    unfulfilled_categories=unfulfilled,
                    allocations=allocations,
                )
            )

            grouped: dict[str, list[SupplierAllocation]] = defaultdict(list)
            for alloc in allocations:
                grouped[alloc.origin_node_id].append(alloc)

            for origin_id, origin_allocs in grouped.items():
                order_items = [
                    SupplyItem(
                        id=alloc.item_id,
                        name=alloc.item_name,
                        category=alloc.category,
                        quantity=alloc.allocated_quantity,
                        unit="units" if alloc.category != "water" else "liters",
                        ready_to_deliver=True,
                        cold_chain=alloc.cold_chain,
                        urgency=assessment.urgency,
                        location_node_id=origin_id,
                    )
                    for alloc in origin_allocs
                ]
                split_note = (
                    f"Partial split fulfillment ({len(grouped)} suppliers) for {assessment.camp_name}"
                    if split_across
                    else f"Direct fulfillment from {origin_id} for {assessment.camp_name}"
                )
                relief_orders.append(
                    ReliefOrder(
                        id=f"ord-{uuid4().hex[:8]}",
                        origin_node_id=origin_id,
                        destination_node_id=assessment.camp_id,
                        items=order_items,
                        priority=assessment.urgency,
                        status="pending",
                        notes=split_note,
                    )
                )

        def _fallback_llm() -> InventoryLLMOutput:
            return self._deterministic_llm_output(ranked_assessments, fulfillments)

        compact_payload = {
            "camps": [
                {
                    "camp_id": a.camp_id,
                    "rescued_headcount": a.rescued_headcount,
                    "hours_remaining": a.hours_remaining,
                    "triage_score": a.triage_score,
                    "water_deficit_liters": a.water_deficit_liters,
                    "food_deficit_packs": a.food_deficit_packs,
                    "medical_deficit_kits": a.medical_deficit_kits,
                }
                for a in ranked_assessments
            ],
            "supplier_inventory": [
                {
                    "supplier_id": i.location_node_id,
                    "item": i.category,
                    "qty": i.quantity,
                    "ready_to_deliver": i.ready_to_deliver,
                }
                for i in inventory
            ],
        }
        prompt = (
            "Calculate hours_remaining, priority_score, allocations from ready_to_deliver hubs first, "
            "and shortage_alert for the highest-priority camp:\n"
            f"{json.dumps(compact_payload, indent=2)}"
        )

        llm_output, used_fallback, fallback_reason = self.llm_client.generate_structured(
            prompt=prompt,
            system_instruction=INVENTORY_SYSTEM_INSTRUCTION,
            response_schema=InventoryLLMOutput,
            fallback_fn=_fallback_llm,
        )

        decision = self._deterministic_decision(fulfillments, relief_orders, llm_output)

        has_shortfall = any(not f.fully_fulfilled for f in fulfillments) or llm_output.shortage_alert
        log_entry = build_log_entry(
            agent_name=self.name,
            agent_role="inventory",
            action="match_inventory_and_split_orders",
            level="warning" if has_shortfall else "info",
            summary=decision.summary,
            related_entity_ids=[o.id for o in relief_orders] + [f.camp_id for f in fulfillments],
            payload={
                "top_camp_id": llm_output.camp_id,
                "top_priority_score": llm_output.priority_score,
                "shortage_alert": llm_output.shortage_alert,
                "camps_processed": len(fulfillments),
                "orders_created": len(relief_orders),
                "split_camps": sum(1 for f in fulfillments if f.split_across_suppliers),
                "used_fallback": used_fallback,
            },
        )

        return InventoryPlanResult(
            camp_assessments=ranked_assessments,
            fulfillments=fulfillments,
            relief_orders=relief_orders,
            remaining_inventory=stock_pool,
            llm_output=llm_output,
            decision=decision,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            log_entry=log_entry,
        )

    @staticmethod
    def _rank_supplier_items(
        stock_pool: list[SupplyItem],
        category: str,
        dest_node: LocationNode | None,
        node_lookup: dict[str, LocationNode],
    ) -> list[tuple[SupplyItem, LocationNode, float]]:
        """Rank ready_to_deliver stock items by hub readiness and proximity."""
        candidates: list[tuple[float, int, SupplyItem, LocationNode, float]] = []
        for idx, item in enumerate(stock_pool):
            if not item.ready_to_deliver or item.quantity <= 0:
                continue
            if item.category.lower() != category.lower():
                continue
            if not item.location_node_id:
                continue
            origin_node = node_lookup.get(item.location_node_id)
            if origin_node is None or not origin_node.operational:
                continue
            if origin_node.node_type not in ("ready_hub", "warehouse"):
                continue
            if dest_node is not None and origin_node.id == dest_node.id:
                continue

            dist_km = (
                haversine_km(origin_node.gps, dest_node.gps)
                if dest_node is not None
                else 0.0
            )
            hub_bonus = -5.0 if origin_node.node_type == "ready_hub" else 0.0
            score = dist_km + hub_bonus
            candidates.append((score, idx, item, origin_node, dist_km))

        candidates.sort(key=lambda row: (row[0], row[1]))
        return [(item, origin_node, dist_km) for _, _, item, origin_node, dist_km in candidates]

    @staticmethod
    def _deterministic_llm_output(
        assessments: list[CampDemandAssessment],
        fulfillments: list[CampFulfillmentSummary],
    ) -> InventoryLLMOutput:
        """Rule-based fallback producing InventoryLLMOutput."""
        if not assessments:
            return InventoryLLMOutput(
                camp_id="none",
                hours_remaining=0.0,
                priority_score=1,
                allocations=[],
                shortage_alert=False,
            )
        top = assessments[0]
        top_fulfillment = next((f for f in fulfillments if f.camp_id == top.camp_id), None)
        allocs = [
            InventoryAllocationItem(
                supplier_id=a.origin_node_id,
                item=a.category,
                qty=a.allocated_quantity,
            )
            for a in (top_fulfillment.allocations if top_fulfillment else [])
        ]
        shortage = any(not f.fully_fulfilled for f in fulfillments)
        priority_int = max(1, min(100, int(round(top.triage_score))))
        return InventoryLLMOutput(
            camp_id=top.camp_id,
            hours_remaining=top.hours_remaining,
            priority_score=priority_int,
            allocations=allocs,
            shortage_alert=shortage,
        )

    @staticmethod
    def _deterministic_decision(
        fulfillments: list[CampFulfillmentSummary],
        relief_orders: list[ReliefOrder],
        llm_output: InventoryLLMOutput,
    ) -> InventoryMatchDecision:
        """Build summary InventoryMatchDecision."""
        prioritized = [f.camp_id for f in fulfillments]
        split_notes = [
            f"Camp {f.camp_id} fulfilled via split orders across "
            f"{len({a.origin_node_id for a in f.allocations})} suppliers."
            for f in fulfillments
            if f.split_across_suppliers
        ]
        restock_alerts = [
            f"Camp {f.camp_id} unfulfilled shortfall: {f.unfulfilled_categories}"
            for f in fulfillments
            if f.unfulfilled_categories
        ]
        summary = (
            f"Matched {len(fulfillments)} camp(s) into {len(relief_orders)} relief order(s) "
            f"(top={llm_output.camp_id}, priority={llm_output.priority_score}/100, "
            f"shortage_alert={llm_output.shortage_alert}); {len(split_notes)} split across suppliers."
        )
        return InventoryMatchDecision(
            prioritized_camp_ids=prioritized,
            split_order_strategy_notes=split_notes,
            restock_alerts=restock_alerts,
            summary=summary,
        )
