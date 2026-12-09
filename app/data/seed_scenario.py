"""Realistic seeded disaster scenario data for emergency response coordination."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pydantic import Field

from app.engines.demand_engine import CampDemandInput
from app.engines.risk_engine import FieldReport, RoadSegment, WeatherCondition
from app.models.schemas import (
    GPSCoordinate,
    HazardZone,
    LocationNode,
    ReliefOrder,
    RescueTeam,
    SOSAlert,
    StrictSchema,
    SupplyItem,
)


class ScenarioSeed(StrictSchema):
    """Complete seeded disaster response scenario state."""

    scenario_name: str
    weather: WeatherCondition
    nodes: list[LocationNode] = Field(default_factory=list)
    segments: list[RoadSegment] = Field(default_factory=list)
    hazards: list[HazardZone] = Field(default_factory=list)
    teams: list[RescueTeam] = Field(default_factory=list)
    camps: list[CampDemandInput] = Field(default_factory=list)
    inventory: list[SupplyItem] = Field(default_factory=list)
    orders: list[ReliefOrder] = Field(default_factory=list)
    sos_alerts: list[SOSAlert] = Field(default_factory=list)
    field_reports: list[FieldReport] = Field(default_factory=list)


def create_seed_scenario(reference_time: datetime | None = None) -> ScenarioSeed:
    """Build a deterministic, realistic multi-node disaster response scenario."""
    now = reference_time or datetime.now(timezone.utc)

    nodes = [
        LocationNode(
            id="wh-central",
            name="Metro Central Relief Warehouse",
            node_type="warehouse",
            gps=GPSCoordinate(latitude=37.7680, longitude=-122.4550),
            capacity=10000,
            current_occupancy=6400,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "drone_airdrop"],
            metadata={"region": "west", "cold_storage": "yes"},
        ),
        LocationNode(
            id="wh-port",
            name="South Bay Logistics Depot",
            node_type="warehouse",
            gps=GPSCoordinate(latitude=37.7380, longitude=-122.4050),
            capacity=8000,
            current_occupancy=5100,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "inflatable_boat"],
            metadata={"region": "south", "cold_storage": "yes"},
        ),
        LocationNode(
            id="hub-north",
            name="Presidio Forward Ready Hub",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7920, longitude=-122.4480),
            capacity=2500,
            current_occupancy=1450,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "drone_airdrop"],
            metadata={"staging": "prepacked"},
        ),
        LocationNode(
            id="hub-east",
            name="Bayshore High-Ground Hub",
            node_type="ready_hub",
            gps=GPSCoordinate(latitude=37.7720, longitude=-122.3920),
            capacity=2500,
            current_occupancy=1600,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "inflatable_boat", "drone_airdrop"],
            metadata={"staging": "prepacked"},
        ),
        LocationNode(
            id="camp-river",
            name="Riverfront Shelter Camp",
            node_type="camp",
            gps=GPSCoordinate(latitude=37.7850, longitude=-122.4080),
            capacity=600,
            current_occupancy=420,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "inflatable_boat", "drone_airdrop"],
            metadata={"sector": "lowland"},
        ),
        LocationNode(
            id="camp-hill",
            name="Twin Peaks Relief Camp",
            node_type="camp",
            gps=GPSCoordinate(latitude=37.7550, longitude=-122.4420),
            capacity=500,
            current_occupancy=280,
            operational=True,
            accessible_vehicles=["4x4_high_clearance", "drone_airdrop"],
            metadata={"sector": "highland"},
        ),
        LocationNode(
            id="camp-creek",
            name="Mission Creek Camp",
            node_type="camp",
            gps=GPSCoordinate(latitude=37.7620, longitude=-122.4150),
            capacity=450,
            current_occupancy=190,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "inflatable_boat", "drone_airdrop"],
            metadata={"sector": "basin"},
        ),
        LocationNode(
            id="evac-ridge",
            name="Civic Ridge Evacuation Site",
            node_type="evacuation_site",
            gps=GPSCoordinate(latitude=37.7980, longitude=-122.4250),
            capacity=1200,
            current_occupancy=310,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance", "drone_airdrop"],
        ),
        LocationNode(
            id="evac-heights",
            name="Pacific Heights Evac Zone",
            node_type="evacuation_site",
            gps=GPSCoordinate(latitude=37.7880, longitude=-122.4350),
            capacity=900,
            current_occupancy=150,
            operational=True,
            accessible_vehicles=["standard_truck", "4x4_high_clearance"],
        ),
        LocationNode(
            id="dp-harbor",
            name="Ferry Terminal Drop Point",
            node_type="delivery_point",
            gps=GPSCoordinate(latitude=37.7950, longitude=-122.3940),
            capacity=400,
            current_occupancy=80,
            operational=True,
            accessible_vehicles=["inflatable_boat", "drone_airdrop", "4x4_high_clearance"],
        ),
    ]

    by_id = {n.id: n for n in nodes}

    def _seg(
        seg_id: str,
        u: str,
        v: str,
        distance_km: float,
        speed_kmh: float,
        terrain: str,
    ) -> RoadSegment:
        return RoadSegment(
            id=seg_id,
            from_node_id=u,
            to_node_id=v,
            start_gps=by_id[u].gps,
            end_gps=by_id[v].gps,
            distance_km=distance_km,
            base_speed_kmh=speed_kmh,
            terrain=terrain,  # type: ignore[arg-type]
            bidirectional=True,
        )

    segments = [
        _seg("seg-whc-hubn", "wh-central", "hub-north", 2.8, 55.0, "paved"),
        _seg("seg-whc-camph", "wh-central", "camp-hill", 1.9, 40.0, "mountain"),
        _seg("seg-whc-campc", "wh-central", "camp-creek", 3.6, 50.0, "urban"),
        _seg("seg-hubn-evach", "hub-north", "evac-heights", 1.3, 55.0, "paved"),
        _seg("seg-evach-evacr", "evac-heights", "evac-ridge", 1.5, 50.0, "paved"),
        _seg("seg-evacr-campr", "evac-ridge", "camp-river", 2.2, 50.0, "coastal"),
        _seg("seg-evacr-dph", "evac-ridge", "dp-harbor", 2.8, 45.0, "coastal"),
        _seg("seg-dph-campr", "dp-harbor", "camp-river", 1.7, 40.0, "coastal"),
        _seg("seg-hube-campr", "hub-east", "camp-river", 2.1, 55.0, "coastal"),
        _seg("seg-hube-campc", "hub-east", "camp-creek", 2.4, 55.0, "urban"),
        _seg("seg-whp-hube", "wh-port", "hub-east", 4.0, 60.0, "paved"),
        _seg("seg-whp-campc", "wh-port", "camp-creek", 2.9, 55.0, "paved"),
        _seg("seg-whp-camph", "wh-port", "camp-hill", 3.8, 38.0, "unpaved"),
        _seg("seg-camph-campc", "camp-hill", "camp-creek", 2.5, 42.0, "unpaved"),
        _seg("seg-campc-campr", "camp-creek", "camp-river", 2.7, 48.0, "urban"),
    ]

    hazards = [
        HazardZone(
            id="haz-hist-basin",
            name="Historical Tidal Flood Basin",
            status="historical",
            danger_rate=55.0,
            center=GPSCoordinate(latitude=37.7870, longitude=-122.4020),
            radius_km=1.4,
            hazard_type="flood",
            reported_at=now - timedelta(days=30),
            resolved_at=now - timedelta(days=28),
        ),
        HazardZone(
            id="haz-hist-slope",
            name="Historical Twin Peaks Escarpment",
            status="historical",
            danger_rate=48.0,
            center=GPSCoordinate(latitude=37.7520, longitude=-122.4380),
            radius_km=1.2,
            hazard_type="landslide",
            reported_at=now - timedelta(days=14),
            resolved_at=now - timedelta(days=12),
        ),
        HazardZone(
            id="haz-act-creek",
            name="Active Creek Overflow Sector",
            status="active",
            danger_rate=64.0,
            center=GPSCoordinate(latitude=37.7640, longitude=-122.4110),
            radius_km=0.9,
            hazard_type="flood",
            reported_at=now - timedelta(hours=2),
        ),
        HazardZone(
            id="haz-act-mud",
            name="Active Hillside Mudslide",
            status="active",
            danger_rate=52.0,
            center=GPSCoordinate(latitude=37.7570, longitude=-122.4480),
            radius_km=0.8,
            hazard_type="landslide",
            reported_at=now - timedelta(hours=1),
        ),
    ]

    teams = [
        RescueTeam(
            id="team-alpha",
            name="Alpha Heavy Truck",
            gps=by_id["wh-central"].gps,
            status="available",
            vehicle_type="standard_truck",
            capacity_kg=2500.0,
            cold_chain_capable=False,
            updated_at=now - timedelta(minutes=2),
        ),
        RescueTeam(
            id="team-bravo",
            name="Bravo 4x4 Overland",
            gps=by_id["hub-north"].gps,
            status="available",
            vehicle_type="4x4_high_clearance",
            capacity_kg=1200.0,
            cold_chain_capable=True,
            updated_at=now - timedelta(minutes=1),
        ),
        RescueTeam(
            id="team-charlie",
            name="Charlie Swiftwater",
            gps=by_id["hub-east"].gps,
            status="available",
            vehicle_type="inflatable_boat",
            capacity_kg=600.0,
            cold_chain_capable=False,
            updated_at=now - timedelta(minutes=3),
        ),
        RescueTeam(
            id="team-delta",
            name="Delta SkyDrop Drone",
            gps=by_id["hub-east"].gps,
            status="available",
            vehicle_type="drone_airdrop",
            capacity_kg=180.0,
            cold_chain_capable=True,
            updated_at=now - timedelta(minutes=1),
        ),
        RescueTeam(
            id="team-echo",
            name="Echo MedEvac 4x4",
            gps=by_id["camp-creek"].gps,
            status="en_route",
            vehicle_type="4x4_high_clearance",
            capacity_kg=900.0,
            cold_chain_capable=True,
            assigned_order_id="ord-seed-echo",
            updated_at=now - timedelta(minutes=4),
        ),
    ]

    camps = [
        CampDemandInput(
            camp_id="camp-river",
            camp_name="Riverfront Shelter Camp",
            rescued_headcount=420,
            critical_patients=12,
            current_water_liters=315.0,   # ~6h remaining at 52.5 L/hr
            current_food_packs=520.0,
            current_medical_kits=24.0,
            danger_rate=45.0,
            cold_chain_medical=True,
        ),
        CampDemandInput(
            camp_id="camp-hill",
            camp_name="Twin Peaks Relief Camp",
            rescued_headcount=280,
            critical_patients=6,
            current_water_liters=420.0,
            current_food_packs=280.0,
            current_medical_kits=28.0,
            danger_rate=35.0,
            cold_chain_medical=True,
        ),
        CampDemandInput(
            camp_id="camp-creek",
            camp_name="Mission Creek Camp",
            rescued_headcount=190,
            critical_patients=4,
            current_water_liters=190.0,
            current_food_packs=190.0,
            current_medical_kits=15.0,
            danger_rate=55.0,
            cold_chain_medical=True,
        ),
    ]

    inventory = [
        SupplyItem(
            id="inv-hubn-water",
            name="Potable Water Jerrycans",
            category="water",
            quantity=450,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            unit_weight_kg=1.0,
            location_node_id="hub-north",
        ),
        SupplyItem(
            id="inv-hube-water",
            name="Staged Water Bladders",
            category="water",
            quantity=500,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            unit_weight_kg=1.0,
            location_node_id="hub-east",
        ),
        SupplyItem(
            id="inv-whc-water",
            name="Bulk Bottled Water",
            category="water",
            quantity=2400,
            unit="liters",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="medium",
            unit_weight_kg=1.0,
            location_node_id="wh-central",
        ),
        SupplyItem(
            id="inv-hubn-food",
            name="MRE Ration Cases",
            category="food",
            quantity=350,
            unit="packs",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="high",
            unit_weight_kg=0.8,
            location_node_id="hub-north",
        ),
        SupplyItem(
            id="inv-whp-food",
            name="Family Dry Ration Kits",
            category="food",
            quantity=1800,
            unit="packs",
            ready_to_deliver=True,
            cold_chain=False,
            urgency="medium",
            unit_weight_kg=0.8,
            location_node_id="wh-port",
        ),
        SupplyItem(
            id="inv-hube-med",
            name="Cold-Chain Trauma & Insulin Kits",
            category="medical",
            quantity=45,
            unit="kits",
            ready_to_deliver=True,
            cold_chain=True,
            urgency="critical",
            unit_weight_kg=2.5,
            location_node_id="hub-east",
        ),
        SupplyItem(
            id="inv-whc-med",
            name="Regional Cold-Chain Medical Packs",
            category="medical",
            quantity=150,
            unit="kits",
            ready_to_deliver=True,
            cold_chain=True,
            urgency="critical",
            unit_weight_kg=2.5,
            location_node_id="wh-central",
        ),
    ]

    seed_orders = [
        ReliefOrder(
            id="ord-seed-echo",
            origin_node_id="wh-port",
            destination_node_id="camp-creek",
            items=[
                SupplyItem(
                    id="seed-med-1",
                    name="Cold-Chain Trauma Kits",
                    category="medical",
                    quantity=10,
                    unit="kits",
                    ready_to_deliver=True,
                    cold_chain=True,
                    urgency="critical",
                    unit_weight_kg=2.5,
                    location_node_id="wh-port",
                )
            ],
            priority="critical",
            status="in_transit",
            assigned_team_id="team-echo",
            created_at=now - timedelta(minutes=10),
            updated_at=now - timedelta(minutes=4),
            notes="Active medical delivery in progress via Echo MedEvac 4x4.",
        )
    ]

    return ScenarioSeed(
        scenario_name="Bay Valley Storm & Flash Flood Response",
        weather=WeatherCondition(
            severity=38.0,
            precipitation_mm_hr=12.0,
            wind_speed_kmh=34.0,
            visibility_km=6.5,
        ),
        nodes=nodes,
        segments=segments,
        hazards=hazards,
        teams=teams,
        camps=camps,
        inventory=inventory,
        orders=seed_orders,
        sos_alerts=[],
        field_reports=[],
    )
