"""
Grid simulation tools — wraps pandapower.
All functions return plain Python dicts/strings so the LangGraph agent can use them directly.
"""

import pandapower as pp
import pandapower.networks as pn
import copy


def load_grid(stress_factor: float = 1.3):
    """
    Load IEEE 9-bus test network, stressed to create realistic N-1 violations.
    stress_factor=1.8 means loads are 80% higher than the base case —
    this simulates peak demand and creates interesting N-1 insecure scenarios.
    """
    net = pn.case9()
    # Scale up loads to stress the grid
    net.load["p_mw"] *= stress_factor
    net.load["q_mvar"] *= stress_factor
    return net


def run_power_flow(net, in_place=False) -> dict:
    """Run AC power flow. Works on a copy by default to avoid mutating shared state."""
    if not in_place:
        net = copy.deepcopy(net)
    try:
        pp.runpp(net, verbose=False)
    except Exception as e:
        return {"converged": False, "error": str(e), "line_loadings": [], "overloaded_lines": []}

    lines = []
    for idx, row in net.res_line.iterrows():
        lines.append({
            "line_id": int(idx),
            "from_bus": int(net.line.at[idx, "from_bus"]),
            "to_bus":   int(net.line.at[idx, "to_bus"]),
            "loading_percent": round(float(row["loading_percent"]), 1),
            "p_from_mw": round(float(row["p_from_mw"]), 2),
        })

    overloaded = [l for l in lines if l["loading_percent"] > 100]
    return {
        "converged": True,
        "line_loadings": lines,
        "overloaded_lines": overloaded,
    }


def simulate_n1_fault(net, line_id: int) -> dict:
    """Trip one line (N-1 contingency). Returns power flow on the modified grid."""
    net_copy = copy.deepcopy(net)
    if line_id not in net_copy.line.index:
        return {"converged": False, "error": f"Line {line_id} does not exist."}
    net_copy.line.at[line_id, "in_service"] = False
    result = run_power_flow(net_copy)
    result["tripped_line"] = line_id
    return result


def scan_all_n1(net) -> list:
    """
    Screen every line for N-1 security. Returns a list of dicts:
      { line_id, secure, overloaded_lines, max_loading_percent }
    Only lines that cause overloads are flagged as insecure.
    """
    results = []
    for line_id in net.line.index:
        r = simulate_n1_fault(net, line_id)
        if not r["converged"]:
            results.append({
                "line_id": int(line_id),
                "secure": False,
                "converged": False,
                "overloaded_lines": [],
                "max_loading_percent": None,
            })
            continue
        loadings = [l["loading_percent"] for l in r["line_loadings"]]
        results.append({
            "line_id": int(line_id),
            "secure": len(r["overloaded_lines"]) == 0,
            "converged": True,
            "overloaded_lines": r["overloaded_lines"],
            "max_loading_percent": round(max(loadings), 1) if loadings else 0,
        })
    return results


def redispatch_generator(net, gen_id: int, new_mw: float) -> dict:
    """Change a generator's active power output. Returns new power flow result."""
    net_copy = copy.deepcopy(net)
    if gen_id not in net_copy.gen.index:
        return {"converged": False, "error": f"Generator {gen_id} does not exist."}
    p_min = float(net_copy.gen.at[gen_id, "min_p_mw"]) if "min_p_mw" in net_copy.gen.columns else 0
    p_max = float(net_copy.gen.at[gen_id, "max_p_mw"]) if "max_p_mw" in net_copy.gen.columns else 999
    if not (p_min <= new_mw <= p_max):
        return {"converged": False, "error": f"Gen {gen_id}: {new_mw} MW out of range [{p_min}, {p_max}]."}
    net_copy.gen.at[gen_id, "p_mw"] = new_mw
    result = run_power_flow(net_copy)
    result["redispatched_gen"] = gen_id
    result["new_mw"] = new_mw
    return result


def rule_based_fix(net, tripped_line: int) -> dict:
    """
    Simple rule-based baseline: if fault causes overload,
    try increasing each generator by 10% steps until grid is secure.
    Returns { fixed, actions_taken, final_result }.
    """
    fault_result = simulate_n1_fault(net, tripped_line)
    if not fault_result["converged"] or not fault_result["overloaded_lines"]:
        return {"fixed": True, "actions_taken": [], "final_result": fault_result}

    actions = []
    net_work = copy.deepcopy(net)

    # Try redispatching each generator by increasing steps until secure
    for attempt in range(20):
        for gen_id in list(net_work.gen.index):
            current_mw = float(net_work.gen.at[gen_id, "p_mw"])
            for delta in [-10, +10]:
                new_mw = current_mw + delta
                if new_mw <= 0:
                    continue
                net_try = copy.deepcopy(net_work)
                net_try.gen.at[gen_id, "p_mw"] = new_mw
                check = simulate_n1_fault(net_try, tripped_line)
                if check["converged"] and not check["overloaded_lines"]:
                    actions.append(f"Gen {gen_id}: {current_mw:.0f} MW → {new_mw:.0f} MW ✓")
                    return {"fixed": True, "actions_taken": actions, "final_result": check}
            # Apply best direction (reduce overload = increase output on stressed grid)
            best_mw = current_mw + 10
            net_work.gen.at[gen_id, "p_mw"] = best_mw
            actions.append(f"Gen {gen_id}: {current_mw:.0f} MW → {best_mw:.0f} MW (adjusting)")

    return {"fixed": False, "actions_taken": actions, "final_result": fault_result}


def get_grid_summary(net) -> str:
    """Human-readable grid summary for the agent."""
    result = run_power_flow(net)
    if not result["converged"]:
        return "Power flow did not converge."

    lines_str = "\n".join(
        f"  Line {l['line_id']} (bus {l['from_bus']}→{l['to_bus']}): {l['loading_percent']}%"
        for l in result["line_loadings"]
    )
    gens_str = "\n".join(
        f"  Gen {i}: bus {row['bus']}, {row['p_mw']} MW"
        for i, row in net.gen.iterrows()
    )
    return f"Lines:\n{lines_str}\n\nGenerators:\n{gens_str}"
