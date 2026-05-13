import numpy as np
import pandas as pd
import random
import ipaddress
from datetime import datetime, timedelta
from collections import Counter
from math import ceil

# ---- Reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---- Dataset size ----
N_ROWS = 10_000  # adjust as needed

# ---- Multi-attack control
MULTI_ATTACK_ENABLED = True
MULTI_ATTACK_PROB = 0.12  # share of rows that are multi-attack

# =========================
# Enforcement overview for the 12 constraints (kept from v2)
# [#1] flow_duration_ms aligns with packet timings (service-level pps model)
# [#2] response_time_ms bounded for automated responses
# [#3] GPS satellites↔fix coherence (No_Fix→0..3, 2D→4..6, 3D→7..9, RTK≥10)
# [#4] flow_entropy strictly in [0,1]
# [#5] packet_size_stddev ≥ 0
# [#6] No_Fix can legitimately be satellites 0..3 (0 allowed)
# [#7] hard cap outliers in response_time_ms
# [#8] enforce per-phase velocity ranges (e.g., En-Route ≥ 8 m/s)
# [#9] service→(protocol,port) authoritative mapping
# [#10] attack_duration derived from observed flow length
# [#11] scenario-appropriate mitigations; benign → N/A/None, no actors
# [#12] internal IPs = RFC1918; external IPs = true public (no reserved/test/mcast)
# =========================

# ---- IP helpers [#12]
def _rand_octet(a, b): return random.randint(a, b)

def pick_internal_ip():
    if random.random() < 0.5:
        return f"10.{_rand_octet(0,255)}.{_rand_octet(0,255)}.{_rand_octet(1,254)}"
    else:
        return f"192.168.{_rand_octet(0,255)}.{_rand_octet(1,254)}"

def pick_public_ip():
    while True:
        ip = f"{_rand_octet(1,223)}.{_rand_octet(0,255)}.{_rand_octet(0,255)}.{_rand_octet(1,254)}"
        a = ipaddress.ip_address(ip)
        if a.is_private or a.is_loopback or a.is_link_local or a.is_multicast or a.is_reserved:
            continue
        s = str(a)
        if s.startswith("192.0.2.") or s.startswith("198.51.100.") or s.startswith("203.0.113."):
            continue
        return ip

def pick_ip(internal=True): return pick_internal_ip() if internal else pick_public_ip()

def choose_weighted(options_with_w):
    items, weights = zip(*options_with_w)
    return random.choices(items, weights=weights, k=1)[0]

# ---- Service / Protocol / Port mapping [#9]
service_map = {
    "MAVLink":        ("UDP", 14550),
    "RTSP":           ("TCP", 554),
    "HTTP":           ("TCP", 80),
    "HTTPS":          ("TCP", 443),
    "DNS":            ("UDP", 53),
    "Telemetry_API":  ("TCP", 8080),
    "Generic_RF_C2":  ("UDP", 14550),
}

# Service packet-per-second bands for timing realism [#1]
service_pps_range = {
    "MAVLink":       (10, 60),
    "Generic_RF_C2": (10, 60),
    "Telemetry_API": (5, 40),
    "RTSP":          (100, 800),
    "HTTP":          (2, 30),
    "HTTPS":         (2, 30),
    "DNS":           (1, 5),
}

# ---- UAV flight phases → ranges
phase_altitude = {
    "Takeoff": (0, 80),
    "Climb": (20, 150),
    "En-Route": (60, 400),
    "Loiter": (10, 120),
    "Landing": (0, 30),  # defined but excluded from sampling
    "Emergency": (0, 60),
}
phase_velocity = {
    "Takeoff": (0, 6),
    "Climb": (4, 12),
    "En-Route": (8, 25),
    "Loiter": (0, 6),
    "Landing": (0, 4),
    "Emergency": (0, 10),
}
uav_phases = list(phase_altitude.keys())
uav_phases_allowed = [p for p in uav_phases if p != "Landing"]

# ---- Scenario → attributes mapping (same mitigations) [#11]
scenario_map = {
    "Benign_Normal": {
        "domain": "benign", "component": "None", "stride": "None",
        "vector": "None", "family": "Benign",
        "services": [("MAVLink", 3), ("RTSP", 2), ("HTTP", 2), ("HTTPS", 2), ("DNS", 1), ("Telemetry_API", 1)],
        "prob_prior": (1, 1), "impact_prior": (1, 1),
        "pasta_phase": "Phase 7 – Risk & Response",
        "mitigations": ["N/A"], "weight": 40,
        "phase_weights": [2, 2, 4, 3, 2, 1],
    },
    "GNSS_Spoofing": {
        "domain": "sensor", "component": "GNSS", "stride": "Spoofing",
        "vector": "Wireless", "family": "Spoofing",
        "services": [("MAVLink", 4), ("Generic_RF_C2", 2), ("Telemetry_API", 1)],
        "prob_prior": (3, 5), "impact_prior": (4, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Anti-Jamming","GNSS Authentication","Multi-sensor Fusion"], "weight": 6,
        "phase_weights": [2, 2, 4, 2, 2, 2],
    },
    "GNSS_Jamming": {
        "domain": "sensor", "component": "GNSS", "stride": "DoS",
        "vector": "Wireless", "family": "DoS",
        "services": [("MAVLink", 3), ("Generic_RF_C2", 2), ("Telemetry_API", 1)],
        "prob_prior": (3, 5), "impact_prior": (3, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Anti-Jamming","Directional Antenna","RTH on GNSS loss"], "weight": 5,
        "phase_weights": [1, 2, 4, 2, 2, 3],
    },
    "IMU_Spoofing": {
        "domain": "sensor", "component": "IMU", "stride": "Spoofing",
        "vector": "Physical", "family": "Spoofing",
        "services": [("MAVLink", 3), ("Telemetry_API", 1)],
        "prob_prior": (2, 4), "impact_prior": (3, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Sensor Redundancy","Anomaly Detection"], "weight": 4,
        "phase_weights": [1, 2, 4, 2, 2, 2],
    },
    "Camera_Feed_Tampering": {
        "domain": "sensor", "component": "Payload/Camera", "stride": "Tampering",
        "vector": "Network", "family": "Tampering",
        "services": [("RTSP", 4), ("HTTP", 1), ("HTTPS", 1)],
        "prob_prior": (2, 4), "impact_prior": (2, 4),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Stream Integrity","Encryption","Access Control"], "weight": 4,
        "phase_weights": [1, 2, 4, 3, 2, 1],
    },
    "C2_Hijack": {
        "domain": "communication", "component": "C2 Link", "stride": "EoP",
        "vector": "Wireless", "family": "Access",
        "services": [("MAVLink", 4), ("Generic_RF_C2", 3)],
        "prob_prior": (2, 4), "impact_prior": (4, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Encrypt C2","Rotate Keys","FHSS"], "weight": 5,
        "phase_weights": [2, 2, 4, 2, 2, 3],
    },
    "Telemetry_Tampering": {
        "domain": "communication", "component": "Telemetry", "stride": "Information Disclosure,Tampering",
        "vector": "Network", "family": "Disclosure",
        "services": [("Telemetry_API", 3), ("HTTP", 2), ("HTTPS", 3)],
        "prob_prior": (2, 4), "impact_prior": (2, 4),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["TLS","Integrity Checks","AuthN/Z"], "weight": 4,
        "phase_weights": [1, 2, 4, 3, 2, 1],
    },
    "Video_Stream_Intercept": {
        "domain": "communication", "component": "Payload/Camera", "stride": "Information Disclosure",
        "vector": "Network", "family": "Disclosure",
        "services": [("RTSP", 4), ("HTTPS", 1)],
        "prob_prior": (2, 4), "impact_prior": (2, 4),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Encrypt Stream","Rotate Keys"], "weight": 3,
        "phase_weights": [1, 2, 4, 3, 2, 1],
    },
    "DDoS": {
        "domain": "network", "component": "Network Stack", "stride": "DoS",
        "vector": "Network", "family": "DoS",
        "services": [("HTTP", 2), ("HTTPS", 2), ("DNS", 1), ("Telemetry_API", 1)],
        "prob_prior": (3, 5), "impact_prior": (3, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Rate Limit","WAF/IDS","Block Source"], "weight": 5,
        "phase_weights": [1, 2, 4, 2, 2, 2],
    },
    "Port_Scanning": {
        "domain": "network", "component": "Network Stack", "stride": "Information Disclosure",
        "vector": "Network", "family": "Recon",
        "services": [("HTTP", 1), ("HTTPS", 1), ("DNS", 1), ("Telemetry_API", 1)],
        "prob_prior": (3, 4), "impact_prior": (1, 2),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Firewall Rules","Block Source","Stealth Scan Detection"], "weight": 4,
        "phase_weights": [1, 2, 3, 2, 2, 1],
    },
    "Botnet_Traffic": {
        "domain": "network", "component": "Network Stack", "stride": "EoP,DoS",
        "vector": "Network", "family": "Malware",
        "services": [("HTTP", 2), ("HTTPS", 2), ("DNS", 1)],
        "prob_prior": (2, 4), "impact_prior": (2, 4),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["IDS Signatures","Block C2","Patch"], "weight": 3,
        "phase_weights": [1, 2, 3, 2, 2, 1],
    },
    "MitM": {
        "domain": "network", "component": "Network Stack", "stride": "Tampering,Information Disclosure",
        "vector": "Network", "family": "Attack",
        "services": [("HTTPS", 3), ("HTTP", 2), ("Telemetry_API", 1)],
        "prob_prior": (2, 4), "impact_prior": (3, 5),
        "pasta_phase": "Phase 6 – Threat Analysis",
        "mitigations": ["Mutual TLS","Cert Pinning","HSTS"], "weight": 3,
        "phase_weights": [1, 2, 4, 3, 2, 1],
    },
}

# Normalize scenario weights and names for sampling
scenario_names = list(scenario_map.keys())
scenario_weights = [scenario_map[k]["weight"] for k in scenario_names]

def pick_phase_for_scenario(scn_name):
    weights = scenario_map[scn_name]["phase_weights"]
    phase_to_w = {p: w for p, w in zip(uav_phases, weights)}
    allowed = [p for p in uav_phases_allowed if phase_to_w.get(p, 0) > 0]
    if not allowed:
        return random.choice(uav_phases_allowed)
    allowed_weights = [phase_to_w[p] for p in allowed]
    return random.choices(allowed, weights=allowed_weights, k=1)[0]

# ---- Multi-attack helpers
def pick_scenario_entry():
    if MULTI_ATTACK_ENABLED and random.random() < MULTI_ATTACK_PROB:
        non_benign = [n for n in scenario_names if n != "Benign_Normal"]
        non_benign_w = [scenario_map[n]["weight"] for n in non_benign]
        primary = random.choices(non_benign, weights=non_benign_w, k=1)[0]
        primary_domain = scenario_map[primary]["domain"]
        candidates = [n for n in non_benign if n != primary]
        def sec_w(n):
            base = scenario_map[n]["weight"]
            return base * (1.8 if scenario_map[n]["domain"] != primary_domain else 1.0)
        secondary = random.choices(candidates, weights=[sec_w(n) for n in candidates], k=1)[0]
        return {"multi_attack": True, "primary": primary, "secondary": secondary}
    else:
        primary = random.choices(scenario_names, weights=scenario_weights, k=1)[0]
        return {"multi_attack": False, "primary": primary, "secondary": None}

def merge_services(s1_services, s2_services=None):
    counter = Counter()
    for svc, w in s1_services: counter[svc] += w
    if s2_services:
        for svc, w in s2_services: counter[svc] += w
    return sorted(counter.items(), key=lambda x: x[1], reverse=True)

def _split_stride_tokens(s):
    if not s or s == "None": return []
    parts = []
    for token in s.replace("|", ",").split(","):
        t = token.strip()
        if t and t != "None": parts.append(t)
    return parts

def combine_stride(s1, s2=None):
    tokens = _split_stride_tokens(s1)
    if s2: tokens += _split_stride_tokens(s2)
    tokens = sorted(set(tokens))
    return "None" if not tokens else "|".join(tokens)

def combine_pasta(p1, p2=None):
    def phase_num_text(p):
        if "Phase" in p:
            try: return int(p.split()[1]), p
            except Exception: return 99, p
        return 99, p
    if not p2: return p1
    n1, t1 = phase_num_text(p1); n2, t2 = phase_num_text(p2)
    return t1 if n1 <= n2 else t2

def combine_priors(p1, p2=None):
    if not p2: return p1
    return (min(p1[0], p2[0]), max(p1[1], p2[1]))

def sample_from_prior(prior_range):
    low, high = prior_range
    return low if low == high else random.randint(low, high)

def risk_label(score: int) -> str:
    s = int(score)
    if 1 <= s <= 5:   return "Low"
    if 6 <= s <= 10:  return "Moderate"
    if 11 <= s <= 15: return "High"
    return "Critical"

# ---- GPS helpers [#3][#6]
def fix_from_satellites(n_sat: int) -> str:
    if n_sat >= 10: return "RTK"
    if 7 <= n_sat <= 9: return "3D"
    if 4 <= n_sat <= 6: return "2D"
    return "No_Fix"

def sample_satellites_for_fix(target_fix: str) -> int:
    if target_fix == "RTK": return random.randint(10, 14)
    if target_fix == "3D":  return random.randint(7, 9)
    if target_fix == "2D":  return random.randint(4, 6)
    return random.randint(0, 3)  # No_Fix

# ---- Timing helpers [#1][#10]
def sample_pps_for(service: str, scn_name: str) -> float:
    lo, hi = service_pps_range[service]
    if scn_name == "DDoS": lo, hi = 500, 2000
    elif scn_name == "Port_Scanning": lo, hi = max(10, lo), max(60, hi)
    return float(random.uniform(lo, hi))

def duration_label_from_ms(ms: int) -> str:
    if ms < 1000: return "Instant"
    elif ms < 10_000: return "Short"
    elif ms < 30_000: return "Sustained"
    else: return "Persistent"

# ---- Response-time helpers [#2][#7]
def automated_for_action(action):
    return action in {"Block Source","Rate Limit","WAF/IDS","RTH on GNSS loss","Initiate_Landing"}

def response_time_for_action(action):
    if action in {"Block Source","Rate Limit","WAF/IDS"}:
        return random.randint(50, 1200)
    if action in {"RTH on GNSS loss","Initiate_Landing"}:
        return random.randint(1500, 6000)
    if action in {"Encrypt C2","Rotate Keys","TLS","Mutual TLS","GNSS Authentication"}:
        return random.randint(300, 2000)
    return random.randint(200, 2000)

# ---------- Utility helpers ----------
def bounded_int(low, high): return int(np.random.randint(low, high + 1))
def bounded_float(low, high): return float(np.random.uniform(low, high))

def pick_session_id(i):
    if i == 0:
        pick_session_id.current_sid = 1
        pick_session_id.left = bounded_int(20, 200)
    if pick_session_id.left == 0:
        pick_session_id.current_sid += 1
        pick_session_id.left = bounded_int(20, 200)
    pick_session_id.left -= 1
    return f"SESS-{pick_session_id.current_sid:06d}"
pick_session_id.current_sid = 0
pick_session_id.left = 0

def next_timestamp(ts: datetime) -> datetime:
    return ts + timedelta(milliseconds=bounded_int(1, 1200))
def pick_uav_id(): return f"UAV-{bounded_int(100, 199)}"
def pick_swarm_role(): return random.choice(["Leader","Follower","Relay","Solo"])

def map_satellites_to_fix(n_sat):
    if n_sat >= 10: return "RTK"
    if n_sat >= 7:  return "3D"
    if n_sat >= 4:  return "2D"
    return "No_Fix"

def pick_threat_actor(domain):
    if domain == "network":        return random.choice(["Remote Attacker","Botnet Operator","Red Team"])
    if domain == "communication":  return random.choice(["RF Adversary","Interception Team","Insider"])
    if domain == "sensor":         return random.choice(["Signal Spoofer","RF Jammer","Maintenance Insider"])
    return "N/A"

_RESOURCE_LEVELS = ["None","Low","Moderate","Substantial","Advanced Lab","Nation-State Grade"]
def _level_to_name(x): return _RESOURCE_LEVELS[int(np.clip(x, 0, 5))]
def pick_resources(complexity, threat_actor):
    base = {"Low":1, "Medium":2.5, "High":3.5}.get(complexity, 2)
    bias = {
        "Red Team": 1.0, "Botnet Operator": 0.5, "Remote Attacker": 0.0,
        "RF Adversary": 0.5, "Interception Team": 0.8, "Insider": -0.2,
        "Signal Spoofer": -0.1, "RF Jammer": 0.5, "Maintenance Insider": -0.1,
        "N/A": 0.0
    }.get(threat_actor, 0.0)
    noise = np.random.uniform(-0.2, 0.2)
    level = round(base + bias + noise)
    return _level_to_name(level)

def pick_complexity(scn_name):
    high = {"C2_Hijack","MitM","Firmware_Mod","GNSS_Spoofing"}
    low  = {"Port_Scanning","Benign_Normal"}
    if scn_name in high: pool = ["Medium","High","High"]
    elif scn_name in low: pool = ["Low","Low","Medium"]
    else: pool = ["Low","Medium","Medium"]
    return random.choice(pool)

def pick_mission_criticality(component):
    if component in {"C2 Link","GNSS"}:                    return random.choice(["High","Critical"])
    if component in {"Flight_Controller","Network Stack"}: return random.choice(["Medium","High"])
    if component in {"Telemetry","Payload/Camera"}:        return random.choice(["Low","Medium"])
    return "Low"

def pick_safety_impact(scn_name, phase):
    severe_set = {"GNSS_Spoofing","GNSS_Jamming","C2_Hijack"}
    if scn_name in severe_set and phase in {"En-Route","Climb","Takeoff"}:
        return random.choice(["Severe","Catastrophic"])
    if scn_name in {"DDoS","MitM"}: return random.choice(["Moderate","Severe"])
    if scn_name == "Benign_Normal": return "None"
    return random.choice(["Low","Moderate"])

def tcp_flags_for_flow(): return random.choice(["SYN","SYN,ACK","PSH,ACK","ACK","FIN,ACK","RST","SYN,PSH,ACK","ACK,FIN"])

def random_ips_for_service(service):
    if service in {"MAVLink","Generic_RF_C2","Telemetry_API"}:
        src = pick_ip(internal=True); dst = pick_ip(internal=True)
    else:
        src = pick_ip(internal=True); dst = pick_ip(internal=False)
    return src, dst

def probability_impact_for_scenario(scn_name):
    low, high = scenario_map[scn_name]["prob_prior"]
    p = int(np.random.randint(low, high + 1))
    low_i, high_i = scenario_map[scn_name]["impact_prior"]
    i = int(np.random.randint(low_i, high_i + 1))
    return p, i

def mitigation_effectiveness_for_action(action):
    mapping = {
        "Anti-Jamming": "Medium","GNSS Authentication": "High","Multi-sensor Fusion": "Medium",
        "Directional Antenna": "Medium","RTH on GNSS loss": "High","Encrypt C2": "High",
        "Rotate Keys": "Medium","FHSS": "Medium","TLS": "High","Integrity Checks": "Medium",
        "AuthN/Z": "High","Encrypt Stream": "High","Rate Limit": "Medium","WAF/IDS": "Medium",
        "Block Source": "High","IDS Signatures": "Medium","Block C2": "High","Patch": "High",
        "Mutual TLS": "High","Cert Pinning": "High","HSTS": "High","N/A": "None"
    }
    return mapping.get(action, random.choice(["Low","Medium","High"]))

def pick_duration_initial(scn_name):
    if scn_name in {"DDoS","Botnet_Traffic","MitM"}: return random.choice(["Sustained","Persistent"])
    if scn_name in {"Port_Scanning"}:                return "Short"
    if scn_name.startswith("GNSS"):                  return random.choice(["Short","Sustained"])
    return random.choice(["Instant","Short","Sustained"])

# ---------- Row generation ----------
rows = []
now = datetime.utcnow() - timedelta(days=7)

for i in range(N_ROWS):
    entry = pick_scenario_entry()
    scn1_name = entry["primary"]
    scn2_name = entry["secondary"]
    multi_attack = entry["multi_attack"]

    scn1 = scenario_map[scn1_name]
    scn2 = scenario_map[scn2_name] if scn2_name else None

    stride = combine_stride(scn1["stride"], scn2["stride"] if scn2 else None)
    pasta  = combine_pasta(scn1["pasta_phase"], scn2["pasta_phase"] if scn2 else None)

    record_id = f"UAV-{i+1:06d}"
    session_id = pick_session_id(i)
    ts = now if i == 0 else next_timestamp(ts)

    merged_services = merge_services(scn1["services"], scn2["services"] if scn2 else None)
    service = choose_weighted(merged_services)
    protocol, dport = service_map[service]
    sport = bounded_int(1024, 65535)
    src_ip, dst_ip = random_ips_for_service(service)

    phase = pick_phase_for_scenario(scn1_name)
    alt_lo, alt_hi = phase_altitude[phase]; vel_lo, vel_hi = phase_velocity[phase]
    uav_altitude_m = bounded_float(alt_lo, alt_hi)
    uav_velocity_mps = bounded_float(vel_lo, vel_hi)
    uav_battery_percent = round(bounded_float(10, 100), 1)
    uav_id = pick_uav_id(); swarm_role = pick_swarm_role()

    # GNSS — sample satellites first, derive fix [#3][#6]
    if scn1["component"] == "GNSS":
        satellites = random.randint(0, 3) if "Jamming" in scn1_name else random.randint(2, 9)
        gps_fix = fix_from_satellites(satellites)
        signal_strength = round(bounded_float(-100, -75), 1)
    else:
        satellites = random.randint(6, 12)
        gps_fix = fix_from_satellites(satellites)
        signal_strength = round(bounded_float(-80, -50), 1)

    # Packets baseline
    def base_packets_for(svc):
        return {
            "MAVLink": (15, 300),
            "Telemetry_API": (10, 240),
            "RTSP": (50, 1400),
            "HTTP": (5, 150),
            "HTTPS": (5, 200),
            "DNS": (1, 10),
            "Generic_RF_C2": (15, 300),
        }[svc]

    fp_lo, fp_hi = base_packets_for(service)
    fp = bounded_int(fp_lo, fp_hi)
    bp = bounded_int(0, max(1, fp // 2))

    if scn1_name == "DDoS":
        fp = bounded_int(500, 5000); bp = bounded_int(0, max(1, fp // 20))
    if scn1_name == "Port_Scanning":
        fp = bounded_int(20, 120); bp = bounded_int(0, 5)
    if scn1_name in {"MitM","Telemetry_Tampering"}:
        fp = bounded_int(30, 400); bp = bounded_int(10, max(12, fp // 3))

    # Sizes with stddev ≥ 0 [#5]
    avg_pkt = float(np.clip(np.random.normal(550, 150), 150, 1400))
    std_pkt = float(np.clip(np.random.normal(80, 40), 0, 300))
    if service == "RTSP":
        avg_pkt = float(np.clip(np.random.normal(800, 180), 300, 1400))
        std_pkt = float(np.clip(np.random.normal(120, 60), 0, 350))

    # Timing realism [#1]
    total_pkts = fp + bp
    pps = sample_pps_for(service, scn1_name) if total_pkts > 0 else 1.0
    flow_seconds = max(total_pkts / pps, 0.001)
    flow_duration_ms = int(ceil(flow_seconds * 1000 * random.uniform(0.98, 1.05)))

    fwd_bytes = int(max(0, fp * avg_pkt + np.random.normal(0, std_pkt * max(1, fp) * 0.1)))
    bwd_bytes = int(max(0, bp * avg_pkt + np.random.normal(0, std_pkt * max(1, bp) * 0.1)))
    seconds = max(flow_duration_ms / 1000.0, 0.001)
    packet_rate = (total_pkts) / seconds
    byte_rate_kbps = ((fwd_bytes + bwd_bytes) * 8.0) / seconds / 1000.0

    flow_entropy = float(np.clip(np.random.normal(0.5, 0.15), 0.0, 1.0))  # [#4]
    if scn1_name in {"DDoS","GNSS_Jamming"}:
        flow_entropy = float(np.clip(flow_entropy + 0.2, 0.0, 1.0))

    p1, i1 = probability_impact_for_scenario(scn1_name)
    if multi_attack and scn2:
        p2, i2 = probability_impact_for_scenario(scn2_name)
        prob = max(p1, p2); imp  = max(i1, i2)
    else:
        prob, imp = p1, i1
    risk = prob * imp
    risk_lbl = risk_label(risk)

    is_attack = 0 if scn1_name == "Benign_Normal" else 1
    attack_domain = scn1["domain"] if not (multi_attack and scn2) else f"{scn1['domain']}|{scn2['domain']}"
    uav_component = scn1["component"]
    vector = scn1["vector"] if not (multi_attack and scn2) else f"{scn1['vector']}|{scn2['vector']}"
    family = scn1["family"] if not (multi_attack and scn2) else f"{scn1['family']}|{scn2['family']}"

    mitigation_action = random.choice(scn1["mitigations"]) if scn1["mitigations"] else "N/A"
    mit_eff = mitigation_effectiveness_for_action(mitigation_action)
    resp_ms = response_time_for_action(mitigation_action)
    auto_resp = automated_for_action(mitigation_action)

    complexity = pick_complexity(scn1_name)
    threat_actor = pick_threat_actor(attack_domain if "|" not in attack_domain else scn1["domain"])
    attacker_resources = pick_resources(complexity, threat_actor)
    duration = pick_duration_initial(scn1_name)
    mission_crit = pick_mission_criticality(uav_component)
    safety_imp = pick_safety_impact(scn1_name, phase)

    tcp_flags = tcp_flags_for_flow() if protocol == "TCP" else None

    if is_attack == 0:
        threat_actor = "N/A"
        attacker_resources = "None"
        family = "Benign"
        vector = "None"
        stride_single = "None"
        mitigation_action = "N/A"
        mit_eff = "None"
        auto_resp = False
    else:
        stride_single = stride

    rows.append({
        "record_id": record_id,
        "session_id": session_id,
        "timestamp": ts.isoformat(timespec="milliseconds") + "Z",

        "multi_attack": "Yes" if multi_attack else "No",
        "primary_attack": scn1_name,
        # >>> rename-friendly field (and keep legacy later) <<<
        "secondary_attack_or_none": scn2_name if (multi_attack and scn2) else "None",

        "combined_stride": stride_single if not (multi_attack and scn2) else stride,
        "combined_pasta": pasta,

        "source_ip": src_ip, "source_port": sport,
        "dest_ip": dst_ip, "dest_port": dport,
        "protocol": protocol, "service": service,

        "flow_duration_ms": flow_duration_ms,
        "fwd_packets": fp, "bwd_packets": bp,
        "fwd_bytes": fwd_bytes, "bwd_bytes": bwd_bytes,
        "packet_rate": round(packet_rate, 3),
        "byte_rate_kbps": round(byte_rate_kbps, 3),
        "avg_packet_size": round(avg_pkt, 2),
        "packet_size_stddev": round(std_pkt, 2),
        "tcp_flags": tcp_flags,
        "flow_entropy": round(flow_entropy, 4),

        "uav_id": uav_id, "uav_swarm_role": swarm_role,
        "uav_operation_phase": phase,
        "uav_component": uav_component,
        "uav_altitude_m": round(uav_altitude_m, 2),
        "uav_velocity_mps": round(uav_velocity_mps, 2),
        "uav_battery_percent": uav_battery_percent,
        "uav_gps_fix": gps_fix,
        "uav_satellites_visible": satellites,
        "uav_signal_strength": signal_strength,

        "attack_domain": attack_domain,
        "attack_family": family,
        "attack_vector": vector,
        "attack_complexity": complexity,
        "attack_duration": duration,  # harmonized later
        "threat_actor": threat_actor,
        "attacker_resources": attacker_resources,

        "probability_score": int(prob),
        "impact_score": int(imp),
        "risk_score": int(risk),
        "risk_label": risk_lbl,

        "mission_criticality": mission_crit,
        "safety_impact": safety_imp,
        "mitigation_action": mitigation_action,
        "mitigation_effectiveness": mit_eff,
        "response_time_ms": resp_ms,
        "automated_response": auto_resp,

        "is_attack": is_attack,
        "confidence_score": round(float(np.clip(np.random.normal(0.8 if is_attack else 0.9, 0.07), 0.4, 0.99)), 3),
        "source_dataset": random.choice(["UAVIDS2025","CICIDS2018","synthetic_rules"]),
        "data_fusion_level": random.choice(["Normalized","Enriched","Feature_Enhanced"]),
    })

df = pd.DataFrame(rows)

# ---------------------------
# Final sanity + smart filling (hard validations)
# ---------------------------

# Legacy compatibility column (optional): keep the old name too
df["secondary_attack"] = df["secondary_attack_or_none"]  # for backward compatibility

# [#9] Protocol/port authoritative from service
df["protocol"] = df["service"].map(lambda s: service_map[s][0])
df["dest_port"] = df["service"].map(lambda s: service_map[s][1])

# [#1] Recompute timing-derived metrics (consistency)
total_pkts = df["fwd_packets"] + df["bwd_packets"]
seconds = (df["flow_duration_ms"].clip(lower=1)) / 1000.0
df["packet_rate"] = (total_pkts / seconds).round(3)
df["byte_rate_kbps"] = (((df["fwd_bytes"] + df["bwd_bytes"]) * 8.0) / seconds / 1000.0).round(3)

# [#4] Entropy clamp
df["flow_entropy"] = df["flow_entropy"].clip(0.0, 1.0)

# [#5] Stddev non-negative
df["packet_size_stddev"] = df["packet_size_stddev"].clip(lower=0.0)

# Non-TCP: tcp_flags=None
df.loc[df["protocol"] != "TCP", "tcp_flags"] = None

# Risk label sync
df["risk_score"] = df["probability_score"] * df["impact_score"]
df["risk_label"] = df["risk_score"].apply(risk_label)

# [#3][#6] GPS coherence
def _cohere_gps(row):
    sat = int(row["uav_satellites_visible"]); fix = row["uav_gps_fix"]
    correct_fix = fix_from_satellites(sat)
    if fix != correct_fix:
        row["uav_gps_fix"] = correct_fix
    if row["uav_gps_fix"] == "No_Fix" and sat > 3:
        row["uav_satellites_visible"] = random.randint(0, 3)
    return row
df = df.apply(_cohere_gps, axis=1)

# [#8] Per-phase velocity range
def _fix_velocity(row):
    lo, hi = phase_velocity[row["uav_operation_phase"]]
    v = float(row["uav_velocity_mps"])
    if v < lo or v > hi:
        row["uav_velocity_mps"] = round(float(np.random.uniform(lo, hi)), 2)
    return row
df = df.apply(_fix_velocity, axis=1)

# [#2][#7] Response time caps by automation
def _fix_response_time(row):
    a = row["mitigation_action"]; ms = int(row["response_time_ms"])
    if automated_for_action(a):
        if a in {"Block Source","Rate Limit","WAF/IDS"}:
            ms = int(np.clip(ms, 50, 1200))
        elif a in {"RTH on GNSS loss","Initiate_Landing"}:
            ms = int(np.clip(ms, 1500, 6000))
        else:
            ms = int(np.clip(ms, 200, 2000))
    else:
        ms = int(np.clip(ms, 300, 4000))
    row["response_time_ms"] = ms
    return row
df = df.apply(_fix_response_time, axis=1)

# [#10] attack_duration from observed flow
df["attack_duration"] = df["flow_duration_ms"].apply(duration_label_from_ms)

# ---------- ML READINESS ADD-ONS ----------

# A) Clear naming for sparse/missing-like column (already added as 'secondary_attack_or_none').
#    We kept 'secondary_attack' too for compatibility; prefer using 'secondary_attack_or_none'.

# B) Normalization of numerical fields (Min–Max to [0,1])
#    Choose a curated set of numerics relevant to networking & telemetry.
numeric_cols = [
    "flow_duration_ms","fwd_packets","bwd_packets","fwd_bytes","bwd_bytes",
    "packet_rate","byte_rate_kbps","avg_packet_size","packet_size_stddev",
    "uav_altitude_m","uav_velocity_mps","uav_battery_percent",
    "uav_satellites_visible","uav_signal_strength",
    "probability_score","impact_score","risk_score","response_time_ms","confidence_score",
    "source_port","dest_port"
]

# Safe min–max function (handles constant columns)
def _minmax(series: pd.Series):
    s = series.astype(float)
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)  # all zeros if no spread
    return (s - mn) / (mx - mn)

df_norm = df.copy()
for col in numeric_cols:
    if col in df_norm.columns:
        df_norm[col + "_norm"] = _minmax(df_norm[col])

# C) Class distribution, weights, and a balanced (undersampled) view
counts = df["is_attack"].value_counts().to_dict()
n_total = len(df)
n_attack = int(counts.get(1, 0))
n_benign = int(counts.get(0, 0))
p_attack = n_attack / n_total if n_total else 0.0
p_benign = n_benign / n_total if n_total else 0.0

# Class weights (for sklearn): w_c = N / (K * n_c), with K=2
K = 2
w_attack = n_total / (K * max(n_attack, 1))
w_benign = n_total / (K * max(n_benign, 1))
class_weights = {0: round(w_benign, 6), 1: round(w_attack, 6)}

# Balanced (undersample majority)
if n_attack == 0 or n_benign == 0:
    df_balanced = df.copy()
else:
    minority_label = 1 if n_attack <= n_benign else 0
    n_min = min(n_attack, n_benign)
    df_min = df[df["is_attack"] == minority_label]
    df_maj = df[df["is_attack"] != minority_label].sample(n=n_min, random_state=SEED)
    df_balanced = pd.concat([df_min, df_maj], axis=0).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

# ---------- Save all outputs ----------
csv_path_raw = "uav_synth_10000_v3.csv"
csv_path_norm = "uav_synth_10000_v3_ml_normalized.csv"
csv_path_bal = "uav_synth_10000_v3_balanced.csv"
xlsx_path_all = "uav_synth_10000_v3_all.xlsx"

# Write CSVs
df.to_csv(csv_path_raw, index=False)
df_norm.to_csv(csv_path_norm, index=False)
df_balanced.to_csv(csv_path_bal, index=False)

# Write a single Excel with four sheets
try:
    with pd.ExcelWriter(xlsx_path_all, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="raw")
        df_norm.to_excel(xw, index=False, sheet_name="ml_normalized")
        df_balanced.to_excel(xw, index=False, sheet_name="ml_balanced")
        meta = pd.DataFrame({
            "metric": ["n_total","n_attack","n_benign","p_attack","p_benign","w_attack","w_benign"],
            "value": [n_total, n_attack, n_benign, p_attack, p_benign, class_weights[1], class_weights[0]]
        })
        meta.to_excel(xw, index=False, sheet_name="meta")
except Exception as e:
    print("Excel write skipped (install openpyxl). Error:", e)

# ---------- Quick console report ----------
print("Saved CSVs:", csv_path_raw, csv_path_norm, csv_path_bal)
print("Saved Excel:", xlsx_path_all)
print("Shape raw / balanced:", df.shape, "/", df_balanced.shape)
print("Class counts:", counts, " -> proportions:", {"attack": round(p_attack,4), "benign": round(p_benign,4)})
print("Suggested class weights (sklearn):", class_weights)
print(df.head(3)[[
    "record_id","primary_attack","secondary_attack_or_none","service","protocol","dest_port",
    "flow_duration_ms","fwd_packets","bwd_packets","packet_rate","attack_duration",
    "uav_gps_fix","uav_satellites_visible","uav_velocity_mps","response_time_ms","is_attack"
]])

