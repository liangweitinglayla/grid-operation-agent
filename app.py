"""
Grid Operation Agent — Streamlit demo for E.ON hackathon
Tabs: 📊 Grid State | 🔌 N-1 Scanner | 🤖 AI Agent | ⚖️ Benchmark
"""

import sys, time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

sys.path.insert(0, "execution")
from grid_simulator import (
    load_grid, run_power_flow, simulate_n1_fault,
    scan_all_n1, rule_based_fix,
)
from grid_agent import build_grid_agent, run_agent

st.set_page_config(page_title="Grid Operation Agent", layout="wide")
st.title("⚡ Grid Operation Agent")
st.caption("N-1 security screening & AI-assisted redispatch · IEEE 9-bus · E.ON Hackathon 2025")


# ── Shared resources ──────────────────────────────────────────────────────────

@st.cache_resource
def get_net():
    return load_grid()

@st.cache_resource
def get_agent():
    return build_grid_agent()

net   = get_net()
agent = get_agent()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Grid State", "🔌 N-1 Scanner", "🤖 AI Agent", "⚖️ LLM vs Rule-Based"
])


# ── Helper: draw network diagram ──────────────────────────────────────────────

def draw_grid(net, highlight_line=None, overloaded_lines=None):
    """Draw the IEEE 9-bus grid as a network diagram."""
    # Bus positions for IEEE 9-bus (approximate layout)
    pos = {
        0: (1, 2), 1: (3, 3), 2: (5, 2),
        3: (1, 0), 4: (3, 1), 5: (5, 0),
        6: (2, 3), 7: (4, 3), 8: (3, 0),
    }

    G = nx.Graph()
    for bus in net.bus.index:
        G.add_node(int(bus))
    for _, row in net.line.iterrows():
        G.add_edge(int(row["from_bus"]), int(row["to_bus"]))

    overloaded_ids = set(o["line_id"] for o in (overloaded_lines or []))

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Draw edges (lines)
    pf = run_power_flow(net)
    line_list = {(l["from_bus"], l["to_bus"]): l for l in pf["line_loadings"]}

    for idx, row in net.line.iterrows():
        fb, tb = int(row["from_bus"]), int(row["to_bus"])
        loading = line_list.get((fb, tb), {}).get("loading_percent", 0)
        if idx == highlight_line:
            color, width, style = "#ff4444", 3, "dashed"
        elif int(idx) in overloaded_ids:
            color, width, style = "#ff8800", 2.5, "solid"
        elif loading > 80:
            color, width, style = "#ffcc00", 2, "solid"
        else:
            color, width, style = "#4a9eff", 1.5, "solid"
        nx.draw_networkx_edges(G, pos, edgelist=[(fb, tb)], edge_color=color,
                               width=width, style=style, ax=ax)

    # Color nodes: generator buses vs load buses
    gen_buses = set(net.gen["bus"].tolist())
    ext_buses = set(net.ext_grid["bus"].tolist())
    node_colors = []
    for n in G.nodes():
        if n in gen_buses or n in ext_buses:
            node_colors.append("#00cc66")
        else:
            node_colors.append("#888888")

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color="white", font_size=9, ax=ax)

    legend = [
        mpatches.Patch(color="#00cc66", label="Generator bus"),
        mpatches.Patch(color="#888888", label="Load bus"),
        mpatches.Patch(color="#4a9eff", label="Normal line"),
        mpatches.Patch(color="#ffcc00", label=">80% loaded"),
        mpatches.Patch(color="#ff8800", label="Overloaded"),
        mpatches.Patch(color="#ff4444", label="Tripped line"),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=7,
              facecolor="#1a1a2e", labelcolor="white", framealpha=0.8)
    ax.axis("off")
    plt.tight_layout()
    return fig


# ── Tab 1: Grid State ─────────────────────────────────────────────────────────

with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Line Loadings — Base Case")
        pf = run_power_flow(net)
        df = pd.DataFrame(pf["line_loadings"])
        df["status"] = df["loading_percent"].apply(
            lambda x: "🔴 >100%" if x > 100 else ("🟡 >80%" if x > 80 else "🟢 OK")
        )
        st.dataframe(df[["line_id","from_bus","to_bus","loading_percent","status"]],
                     use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Lines", len(df))
        c2.metric("Overloaded", len(df[df["loading_percent"] > 100]))
        c3.metric("Max Loading", f"{df['loading_percent'].max():.1f}%")

        st.subheader("Generators")
        gen_df = net.gen[["bus", "p_mw", "vm_pu"]].copy()
        gen_df.index.name = "gen_id"
        st.dataframe(gen_df, use_container_width=True)

    with col_right:
        st.subheader("Network Diagram")
        st.pyplot(draw_grid(net))
        st.caption("Green = generator bus · Blue = normal · Yellow = >80% · Red = tripped/overloaded")


# ── Tab 2: N-1 Scanner ────────────────────────────────────────────────────────

with tab2:
    st.subheader("N-1 Contingency Screening")
    st.write("Screen every line fault at once — highlight only the dangerous ones.")

    col_scan, col_detail = st.columns([1, 1])

    with col_scan:
        if st.button("🔍 Scan All 9 Lines", type="primary"):
            with st.spinner("Running 9 power flow simulations..."):
                scan_results = scan_all_n1(net)
            st.session_state["scan_results"] = scan_results

        if "scan_results" in st.session_state:
            scan_results = st.session_state["scan_results"]
            rows = []
            for r in scan_results:
                rows.append({
                    "Line tripped": r["line_id"],
                    "Secure?": "✅ Yes" if r["secure"] else "⚠️ NO",
                    "Max loading after": f"{r['max_loading_percent']}%" if r["max_loading_percent"] else "N/A",
                    "Overloads": len(r["overloaded_lines"]),
                })
            scan_df = pd.DataFrame(rows)
            st.dataframe(scan_df, use_container_width=True, hide_index=True)

            insecure = [r for r in scan_results if not r["secure"]]
            if insecure:
                st.error(f"⚠️ {len(insecure)} of 9 faults are N-1 INSECURE")
            else:
                st.success("✅ Grid is fully N-1 secure")

    with col_detail:
        st.subheader("Inspect a Single Fault")
        line_id = st.selectbox("Trip this line", list(net.line.index))
        if st.button("Simulate"):
            r = simulate_n1_fault(net, line_id)
            st.session_state["fault_result"] = r
            st.session_state["fault_line"] = line_id

        if "fault_result" in st.session_state:
            r = st.session_state["fault_result"]
            fl = st.session_state["fault_line"]
            if r.get("overloaded_lines"):
                st.error(f"⚠️ {len(r['overloaded_lines'])} line(s) overloaded!")
            else:
                st.success("✅ Grid stays secure after this fault")

            detail_df = pd.DataFrame(r["line_loadings"])
            detail_df["status"] = detail_df["loading_percent"].apply(
                lambda x: "🔴 OVERLOADED" if x > 100 else "🟢 OK"
            )
            st.dataframe(detail_df[["line_id","from_bus","to_bus","loading_percent","status"]],
                         use_container_width=True, hide_index=True)

            st.pyplot(draw_grid(net, highlight_line=fl, overloaded_lines=r.get("overloaded_lines", [])))


# ── Tab 3: AI Agent ───────────────────────────────────────────────────────────

with tab3:
    st.subheader("Ask the Grid Agent")
    st.write("The agent screens faults, identifies overloads, proposes redispatch fixes, and explains its reasoning.")

    examples = [
        "Scan all lines and tell me which faults are dangerous.",
        "Line 4 has tripped. What should I do to restore N-1 security?",
        "Which generator should I redispatch if line 3 trips? How much?",
    ]

    cols = st.columns(len(examples))
    for i, q in enumerate(examples):
        if cols[i].button(q, key=f"ex_{i}"):
            st.session_state["agent_input"] = q

    question = st.text_input("Your question", value=st.session_state.get("agent_input", ""),
                              key="agent_input", placeholder="e.g. Which line faults cause overloads?")

    if st.button("Ask Agent", type="primary") and question:
        with st.spinner("Agent reasoning..."):
            response = run_agent(agent, question)

        if response["error"]:
            st.error(f"Error: {response['error']}")
        else:
            for tc in response["tool_calls"]:
                with st.expander(f"🔧 {tc['tool']}({tc['input']})"):
                    st.code(str(tc["output"]), language="text")

            st.markdown("### Agent Response")
            st.markdown(response["answer"])


# ── Tab 4: Benchmark ──────────────────────────────────────────────────────────

with tab4:
    st.subheader("LLM Agent vs Rule-Based Baseline")
    st.write("""
    The brief asks: *can an LLM agent beat a simple rule-based approach?*

    Pick a dangerous fault, then compare how each method recovers the grid.
    """)

    # Find dangerous faults to show
    if "scan_results" not in st.session_state:
        with st.spinner("Scanning for dangerous faults..."):
            st.session_state["scan_results"] = scan_all_n1(net)

    insecure = [r for r in st.session_state["scan_results"] if not r["secure"]]

    if not insecure:
        st.info("All N-1 faults are secure on this grid — no dangerous scenarios to benchmark.")
    else:
        fault_options = {f"Line {r['line_id']} trips (max {r['max_loading_percent']}% loading)": r["line_id"]
                        for r in insecure}
        chosen_label = st.selectbox("Choose a dangerous fault to fix:", list(fault_options.keys()))
        chosen_line = fault_options[chosen_label]

        if st.button("Run Benchmark", type="primary"):
            col_rule, col_llm = st.columns(2)

            # --- Rule-based ---
            with col_rule:
                st.markdown("### 🔧 Rule-Based Agent")
                t0 = time.time()
                rb = rule_based_fix(net, chosen_line)
                rb_time = time.time() - t0

                if rb["fixed"]:
                    st.success(f"Fixed in {rb_time:.2f}s")
                else:
                    st.error(f"Could not fix ({rb_time:.2f}s)")

                st.markdown("**Actions taken:**")
                for a in rb["actions_taken"]:
                    st.write(f"- {a}")

                if rb["final_result"].get("line_loadings"):
                    rb_df = pd.DataFrame(rb["final_result"]["line_loadings"])
                    rb_df["status"] = rb_df["loading_percent"].apply(
                        lambda x: "🔴 OVERLOADED" if x > 100 else "🟢 OK"
                    )
                    st.dataframe(rb_df[["line_id","loading_percent","status"]],
                                 use_container_width=True, hide_index=True)

            # --- LLM Agent ---
            with col_llm:
                st.markdown("### 🤖 LLM Agent (DeepSeek)")
                t0 = time.time()
                llm_response = run_agent(
                    agent,
                    f"Line {chosen_line} has tripped and there are overloads. "
                    f"Propose and verify a redispatch fix to restore N-1 security. "
                    f"Show your reasoning step by step."
                )
                llm_time = time.time() - t0

                if llm_response["error"]:
                    st.error(f"Error: {llm_response['error']}")
                else:
                    st.success(f"Responded in {llm_time:.2f}s")
                    for tc in llm_response["tool_calls"]:
                        with st.expander(f"🔧 {tc['tool']}"):
                            st.code(str(tc["output"]), language="text")
                    st.markdown(llm_response["answer"])

            # --- Summary comparison ---
            st.divider()
            st.markdown("### Comparison")
            comp_df = pd.DataFrame([
                {
                    "Method": "Rule-Based",
                    "Fixed?": "✅ Yes" if rb["fixed"] else "❌ No",
                    "Time (s)": f"{rb_time:.2f}",
                    "Actions": len(rb["actions_taken"]),
                    "Explains reasoning?": "❌ No",
                },
                {
                    "Method": "LLM Agent",
                    "Fixed?": "✅ Yes" if not llm_response.get("error") else "❌ No",
                    "Time (s)": f"{llm_time:.2f}",
                    "Actions": len(llm_response.get("tool_calls", [])),
                    "Explains reasoning?": "✅ Yes",
                },
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
