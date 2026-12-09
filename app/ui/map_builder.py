"""Accessible Folium geospatial map builder with pattern, icon, and text-badge encoding."""

from __future__ import annotations

from typing import Any

import folium

ALL_MAP_LAYERS: list[str] = [
    "Warehouses",
    "Ready Hubs",
    "Camps",
    "Evacuation Sites",
    "Delivery Points",
    "Rescue Teams",
    "Past Danger Zones",
    "Active Danger Zones",
    "Safe & Rerouted Paths",
]


def format_danger_badge(danger_rate: float, is_blocked: bool = False, is_flooded: bool = False) -> str:
    """Return an explicit non-color text severity badge (e.g., HIGH 85%, MED 50%, SAFE 12%)."""
    rounded = int(round(danger_rate))
    if is_blocked:
        return f"BLOCKED {rounded}%"
    if is_flooded:
        return f"FLOODED {rounded}%"
    if danger_rate >= 70.0:
        return f"HIGH {rounded}%"
    if danger_rate >= 40.0:
        return f"MED {rounded}%"
    return f"SAFE {rounded}%"


def _node_style(node_type: str) -> tuple[str, str, str]:
    """Return (short_tag, marker_color, fontawesome_icon) for each LocationNodeType."""
    mapping = {
        "warehouse": ("[WH]", "darkblue", "industry"),
        "ready_hub": ("[HUB]", "cadetblue", "cubes"),
        "camp": ("[CAMP]", "orange", "home"),
        "evacuation_site": ("[EVAC]", "purple", "flag"),
        "delivery_point": ("[DROP]", "darkgreen", "map-pin"),
    }
    return mapping.get(node_type, ("[NODE]", "gray", "circle"))


def _vehicle_icon(vehicle_type: str) -> str:
    """Return FontAwesome icon name for a rescue team's vehicle_type."""
    icons = {
        "standard_truck": "truck",
        "truck": "truck",
        "4x4_high_clearance": "car",
        "ambulance": "ambulance",
        "inflatable_boat": "ship",
        "boat": "ship",
        "drone_airdrop": "paper-plane",
        "drone": "paper-plane",
        "helicopter": "helicopter",
    }
    return icons.get(vehicle_type, "users")


def build_command_map(
    state: dict[str, Any],
    enabled_layers: set[str] | None = None,
    responder_gps: dict[str, Any] | None = None,
) -> folium.Map:
    """Construct a high-contrast, icon/pattern/text-encoded Folium map from live /state JSON."""
    layers = set(ALL_MAP_LAYERS) if enabled_layers is None else enabled_layers
    nodes = state.get("nodes", [])
    segments = state.get("segments", [])
    hazards = state.get("hazards", [])
    teams = state.get("teams", [])
    hq_pins = state.get("hq_pins", [])
    active_routes = state.get("active_routes", {})
    network_risk = state.get("network_risk", {})
    segment_risks = network_risk.get("segment_risks", {})
    zone_risks = network_risk.get("zone_risks", {})
    camps_by_id = {c["camp_id"]: c for c in state.get("camp_assessments", [])}

    if nodes:
        avg_lat = sum(n["gps"]["latitude"] for n in nodes) / len(nodes)
        avg_lon = sum(n["gps"]["longitude"] for n in nodes) / len(nodes)
    else:
        avg_lat, avg_lon = 37.7749, -122.4194

    fmap = folium.Map(
        location=[avg_lat, avg_lon],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    node_lookup = {n["id"]: n for n in nodes}

    layer_groups = {
        "warehouse": folium.FeatureGroup(name="Warehouses [WH]", show="Warehouses" in layers),
        "ready_hub": folium.FeatureGroup(name="Ready Hubs [HUB]", show="Ready Hubs" in layers),
        "camp": folium.FeatureGroup(name="Camps [CAMP]", show="Camps" in layers),
        "evacuation_site": folium.FeatureGroup(
            name="Evacuation Sites [EVAC]", show="Evacuation Sites" in layers
        ),
        "delivery_point": folium.FeatureGroup(
            name="Delivery Points [DROP]", show="Delivery Points" in layers
        ),
    }
    teams_group = folium.FeatureGroup(name="Rescue Teams (GPS)", show="Rescue Teams" in layers)
    past_hazards_group = folium.FeatureGroup(
        name="Past Danger Zones (Dashed)", show="Past Danger Zones" in layers
    )
    active_hazards_group = folium.FeatureGroup(
        name="Active Danger Zones (Solid)", show="Active Danger Zones" in layers
    )
    paths_group = folium.FeatureGroup(
        name="Safe & Rerouted Paths", show="Safe & Rerouted Paths" in layers
    )

    # 1. Road segments & active safe/rerouted paths
    if "Safe & Rerouted Paths" in layers:
        rerouted_seg_ids: set[str] = set()
        active_seg_ids: set[str] = set()
        for route in active_routes.values():
            for seg_id in route.get("segment_ids", []):
                active_seg_ids.add(seg_id)
                if route.get("recalculated"):
                    rerouted_seg_ids.add(seg_id)

        for seg in segments:
            seg_id = seg["id"]
            risk = segment_risks.get(seg_id, {})
            danger_rate = float(risk.get("danger_rate", 0.0))
            is_blocked = bool(risk.get("is_blocked", False))
            is_flooded = bool(risk.get("is_flooded", False))
            badge = format_danger_badge(danger_rate, is_blocked=is_blocked, is_flooded=is_flooded)

            coords = [
                [seg["start_gps"]["latitude"], seg["start_gps"]["longitude"]],
                [seg["end_gps"]["latitude"], seg["end_gps"]["longitude"]],
            ]

            if is_blocked or danger_rate >= 70.0:
                color = "#B91C1C"  # high-contrast crimson
                dash = "10 6"
                weight = 5
                pattern_label = "BLOCKED / HAZARD CORRIDOR"
            elif seg_id in rerouted_seg_ids:
                color = "#1D4ED8"  # high-contrast blue
                dash = "4 4"
                weight = 6
                pattern_label = "REROUTED PATH"
            elif seg_id in active_seg_ids:
                color = "#047857"  # high-contrast emerald
                dash = None
                weight = 6
                pattern_label = "ACTIVE SAFE PATH"
            elif danger_rate >= 40.0 or is_flooded:
                color = "#B45309"  # high-contrast amber
                dash = "6 4"
                weight = 4
                pattern_label = "CAUTION CORRIDOR"
            else:
                color = "#4B5563"
                dash = None
                weight = 3
                pattern_label = "ROAD SEGMENT"

            tooltip = f"[{badge}] {seg_id} ({seg['terrain']}) — {pattern_label}"
            folium.PolyLine(
                locations=coords,
                color=color,
                weight=weight,
                opacity=0.9,
                dash_array=dash,
                tooltip=tooltip,
                popup=folium.Popup(tooltip, max_width=280),
            ).add_to(paths_group)

        # Direct drone airdrop arcs when fallback_airdrop_used is True
        for order_id, route in active_routes.items():
            if route.get("fallback_airdrop_used"):
                origin = node_lookup.get(route["origin_node_id"])
                dest = node_lookup.get(route["destination_node_id"])
                if origin and dest:
                    folium.PolyLine(
                        locations=[
                            [origin["gps"]["latitude"], origin["gps"]["longitude"]],
                            [dest["gps"]["latitude"], dest["gps"]["longitude"]],
                        ],
                        color="#6D28D9",
                        weight=5,
                        dash_array="2 8",
                        tooltip=f"[DRONE AIRDROP] {order_id}: {origin['id']} -> {dest['id']}",
                    ).add_to(paths_group)

    # 2. Past vs Active Hazard Zones (patterns + icons + explicit text badges)
    for hazard in hazards:
        is_active = hazard["status"] == "active"
        target_name = "Active Danger Zones" if is_active else "Past Danger Zones"
        if target_name not in layers:
            continue

        danger = float(hazard["danger_rate"])
        badge = format_danger_badge(danger)
        status_tag = "ACTIVE" if is_active else "PAST"
        center = [hazard["center"]["latitude"], hazard["center"]["longitude"]]
        radius_m = float(hazard["radius_km"]) * 1000.0

        circle_color = "#991B1B" if (is_active and danger >= 70.0) else ("#B45309" if is_active else "#4B5563")
        fill_color = "#EF4444" if (is_active and danger >= 70.0) else ("#F59E0B" if is_active else "#9CA3AF")
        dash = None if is_active else "8 6"

        popup_text = (
            f"<b>[{status_tag} | {badge}] {hazard['name']}</b><br>"
            f"Type: {hazard['hazard_type']} | Radius: {hazard['radius_km']} km"
        )
        folium.Circle(
            location=center,
            radius=radius_m,
            color=circle_color,
            weight=3,
            dash_array=dash,
            fill=True,
            fill_color=fill_color,
            fill_opacity=0.28 if is_active else 0.14,
            tooltip=f"[{status_tag} {badge}] {hazard['name']}",
            popup=folium.Popup(popup_text, max_width=280),
        ).add_to(active_hazards_group if is_active else past_hazards_group)

        folium.Marker(
            location=center,
            icon=folium.Icon(
                color="red" if (is_active and danger >= 70.0) else ("orange" if is_active else "gray"),
                icon="exclamation-triangle" if is_active else "history",
                prefix="fa",
            ),
            tooltip=f"[{status_tag} {badge}] {hazard['name']}",
        ).add_to(active_hazards_group if is_active else past_hazards_group)

    # HQ Pinned SOS / Watchdog Incidents
    if "Active Danger Zones" in layers:
        for pin in hq_pins:
            loc = [pin["gps"]["latitude"], pin["gps"]["longitude"]]
            folium.Marker(
                location=loc,
                icon=folium.Icon(color="darkred", icon="bell", prefix="fa"),
                tooltip=f"[HQ PIN | {pin['severity'].upper()}] {pin['source_id']}: {pin['reason']}",
                popup=folium.Popup(f"<b>HQ PIN ({pin['source_type']})</b><br>{pin['reason']}", max_width=280),
            ).add_to(active_hazards_group)

    # 3. Location Nodes (warehouses, ready_hubs, camps, evacuation_sites, delivery_points)
    layer_name_by_type = {
        "warehouse": "Warehouses",
        "ready_hub": "Ready Hubs",
        "camp": "Camps",
        "evacuation_site": "Evacuation Sites",
        "delivery_point": "Delivery Points",
    }
    for node in nodes:
        ntype = node["node_type"]
        if layer_name_by_type.get(ntype) not in layers:
            continue

        tag, marker_color, icon_name = _node_style(ntype)
        z_risk = zone_risks.get(node["id"], {})
        danger = float(z_risk.get("danger_rate", 0.0))
        badge = format_danger_badge(
            danger,
            is_blocked=bool(z_risk.get("is_blocked", False)),
            is_flooded=bool(z_risk.get("is_flooded", False)),
        )

        extra = ""
        if ntype == "camp" and node["id"] in camps_by_id:
            c = camps_by_id[node["id"]]
            extra = (
                f"<br>Headcount: {c['rescued_headcount']} | "
                f"Hours Left: {c['hours_remaining']}h ({c['limiting_resource']}) | "
                f"Triage: {c['triage_score']}"
            )

        popup_html = (
            f"<b>{tag} {node['name']}</b> ({node['id']})<br>"
            f"Risk Badge: <b>{badge}</b> | Occupancy: {node['current_occupancy']}/{node['capacity']}"
            f"{extra}"
        )
        folium.Marker(
            location=[node["gps"]["latitude"], node["gps"]["longitude"]],
            icon=folium.Icon(color=marker_color, icon=icon_name, prefix="fa"),
            tooltip=f"{tag} {node['name']} — {badge}",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(layer_groups[ntype])

    # 4. Rescue Teams (GPS)
    if "Rescue Teams" in layers:
        for team in teams:
            t_status = team["status"].upper()
            v_type = team["vehicle_type"]
            color = "green" if t_status == "AVAILABLE" else ("blue" if t_status in ("EN_ROUTE", "ON_SITE") else "black")
            popup_html = (
                f"<b>[TEAM] {team['name']}</b> ({team['id']})<br>"
                f"Status: <b>{t_status}</b> | Vehicle: {v_type}<br>"
                f"Cold-Chain: {'YES' if team['cold_chain_capable'] else 'NO'} | Order: {team.get('assigned_order_id') or 'None'}"
            )
            folium.Marker(
                location=[team["gps"]["latitude"], team["gps"]["longitude"]],
                icon=folium.Icon(color=color, icon=_vehicle_icon(v_type), prefix="fa"),
                tooltip=f"[TEAM | {t_status}] {team['name']} ({v_type})",
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(teams_group)

    # 5. Live Field Responder browser GPS (navigator.geolocation)
    if responder_gps and "latitude" in responder_gps and "longitude" in responder_gps:
        lat = float(responder_gps["latitude"])
        lon = float(responder_gps["longitude"])
        acc = responder_gps.get("accuracy_m")
        acc_text = f" (±{int(acc)}m)" if isinstance(acc, (int, float)) and acc > 0 else ""
        my_gps_group = folium.FeatureGroup(name="My Live GPS [RESPONDER]", show=True)
        if isinstance(acc, (int, float)) and acc > 0:
            folium.Circle(
                location=[lat, lon],
                radius=float(acc),
                color="#7C3AED",
                weight=2,
                dash_array="5 5",
                fill=True,
                fill_color="#8B5CF6",
                fill_opacity=0.12,
                tooltip=f"[MY LIVE GPS] Accuracy radius{acc_text}",
            ).add_to(my_gps_group)
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color="purple", icon="crosshairs", prefix="fa"),
            tooltip=f"[MY LIVE GPS] Responder {lat:.5f}, {lon:.5f}{acc_text}",
            popup=folium.Popup(
                f"<b>[MY LIVE GPS] Field Responder</b><br>Lat: {lat:.6f}<br>Lon: {lon:.6f}{acc_text}",
                max_width=260,
            ),
        ).add_to(my_gps_group)
        my_gps_group.add_to(fmap)

    for grp in layer_groups.values():
        grp.add_to(fmap)
    teams_group.add_to(fmap)
    past_hazards_group.add_to(fmap)
    active_hazards_group.add_to(fmap)
    paths_group.add_to(fmap)

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap
