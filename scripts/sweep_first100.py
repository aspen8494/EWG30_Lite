"""Run the EWG30_Lite (lite) engine on the first 100 campaigns of
scenario 135.120.100 and compile glass compositions + glass-former (GFC)
results into a spreadsheet.

Basis: published-tag rebuild build_layers_app_d.py 135.120.100 0.90 in
ewg_app, then build_farm_mission(scenario_tag='135.120.100') ->
blend_vector(recipe) -> lite engine formulate() per campaign.
Outputs sweep_lite_first100.xlsx + sweep_lite_first100.json in scripts/.
"""
import json, os, subprocess, sys, time

EWG_APP = "/Users/aspen_mb/Documents/Hanford_Tank_BBI/ewg_app"
LITE = "/Users/aspen_mb/Documents/EWG30_Lite"
TAG = "135.120.100"
HERE = os.path.dirname(__file__)
sys.path.insert(0, LITE)

rv = subprocess.run([sys.executable, "build_layers_app_d.py", TAG, "0.90"],
                    capture_output=True, text=True, cwd=EWG_APP, timeout=600)
assert rv.returncode == 0, rv.stderr

sys.path.insert(0, EWG_APP)
from ewg.campaign_builder import build_farm_mission   # noqa: E402
from ewg.mission import blend_vector                  # noqa: E402

mission = build_farm_mission(wac_scalings=None, max_campaigns=250,
                             scenario_tag=TAG, verbose=False)
camps = mission["campaigns"][:100]
print(f"campaigns: {len(mission['campaigns'])}, running first {len(camps)}")

from ewg30lite.ewg.optimize import formulate, FULL_OXIDES, GFC_NAMES  # noqa: E402

rows = []
for c in camps:
    t0 = time.perf_counter()
    waste, _ = blend_vector(c["recipe"])
    res = formulate(dict(waste), verbose=False)
    dt = time.perf_counter() - t0
    # single-feed sanity gate
    dx = dict(res["x"])
    sum_x = dx.get("Waste", 0.0) + sum(dx.get(g, 0.0) for g in GFC_NAMES)
    wl = res["waste_loading"]
    rows.append({
        "campaign": c["campaign"], "mode": c.get("mode"),
        "quadrant": c.get("quadrant"), "volume_kL": c.get("volume_kL"),
        "waste_kg": c.get("waste_kg"), "wl": wl,
        "success": bool(res["success"]), "message": res.get("message", ""),
        "t_s": dt, "sum_x_Waste_plus_GFC": sum_x,
        "glass_kg": c.get("waste_kg", 0) / wl if wl else None,
        "wl_physical": res.get("wl_physical"),
        "glass": {o: res["glass"].get(o, 0.0) for o in FULL_OXIDES},
        "x": dx, "gfc_raw": res["gfc_raw_mass_fraction"],
    })
    print(f"c{c['campaign']:3d} wl={wl:.6f} ok={res['success']} "
          f"sumx-1={sum_x-1:+.2e} t={dt:.2f}s", flush=True)

json.dump({"rows": rows, "full_oxides": FULL_OXIDES, "gfc_names": GFC_NAMES},
          open(os.path.join(HERE, "sweep_lite_first100.json"), "w"), indent=1)
print("json written")
