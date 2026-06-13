"""
LangGraph ReAct agent for N-1 grid security.
Tools: check fault, scan all lines, redispatch generator, get grid state.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from grid_simulator import (
    load_grid, simulate_n1_fault, scan_all_n1,
    redispatch_generator, get_grid_summary,
)

load_dotenv()

_net = load_grid()

SYSTEM_PROMPT = """You are an expert power grid operator at E.ON responsible for N-1 security.

N-1 rule: after losing any single line, no remaining line may exceed 100% loading.

Your tools:
- check_n1_fault(line_id): trip a specific line, see what overloads
- scan_all_faults(): screen all 9 lines at once, returns only the dangerous ones
- adjust_generator(gen_id, new_mw): redispatch a generator to relieve overload
- get_base_grid(): current grid state before any fault

Grid: IEEE 9-bus under peak demand (130% load). 3 generators (IDs 0,1,2). 9 lines (IDs 0–8).

Rules:
- Call each tool at most ONCE per question unless you need to verify a fix.
- After scan_all_faults or check_n1_fault returns results, immediately provide your analysis — do not call more tools unless verifying a proposed fix.
- After adjust_generator, call check_n1_fault once to verify, then give your final answer.
- Never repeat the same tool call twice.
- Be concise. Operators need fast, clear decisions.
"""


def build_grid_agent():
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        temperature=0,
    )

    @tool
    def check_n1_fault(line_id: int) -> str:
        """Trip one line and report which other lines overload. Call this once per fault — do not repeat."""
        r = simulate_n1_fault(_net, line_id)
        if not r.get("converged"):
            return f"Power flow diverged after tripping line {line_id} — island formed, severe fault."
        overloaded = r["overloaded_lines"]
        lines_str = "\n".join(
            f"  Line {l['line_id']} ({l['from_bus']}→{l['to_bus']}): {l['loading_percent']}%"
            + (" ← OVERLOADED" if l["loading_percent"] > 100 else "")
            for l in r["line_loadings"]
        )
        if overloaded:
            over_str = ", ".join(f"line {o['line_id']} at {o['loading_percent']}%" for o in overloaded)
            return f"INSECURE: tripping line {line_id} overloads {over_str}.\nAll line loadings:\n{lines_str}\nYou now have enough information to propose a fix."
        return f"SECURE: tripping line {line_id} causes no overloads.\nAll line loadings:\n{lines_str}"

    @tool
    def scan_all_faults() -> str:
        """Screen all 9 lines for N-1 security in one call. Use this first to find which faults are dangerous."""
        results = scan_all_n1(_net)
        insecure = [r for r in results if not r["secure"] and r["max_loading_percent"]]
        secure_count = len([r for r in results if r["secure"]])
        if not insecure:
            return f"All 9 N-1 contingencies are SECURE. No action needed."
        lines = []
        for r in insecure:
            overloads = ", ".join(
                f"line {o['line_id']} ({o['from_bus']}→{o['to_bus']}) at {o['loading_percent']}%"
                for o in r["overloaded_lines"]
            )
            lines.append(f"  Trip line {r['line_id']}: overloads {overloads}")
        return (
            f"{secure_count} faults SECURE, {len(insecure)} INSECURE:\n" + "\n".join(lines) +
            "\nYou now have a complete screening result. Summarise and recommend fixes."
        )

    @tool
    def adjust_generator(gen_id: int, new_mw: float) -> str:
        """Redispatch generator gen_id to new_mw MW. Call once, then verify with check_n1_fault."""
        r = redispatch_generator(_net, gen_id, new_mw)
        if not r.get("converged"):
            return r.get("error", "Redispatch failed — power flow diverged.")
        overloaded = r["overloaded_lines"]
        if overloaded:
            over_str = ", ".join(f"line {o['line_id']} at {o['loading_percent']}%" for o in overloaded)
            return f"Gen {gen_id} set to {new_mw} MW. Base grid still has overloads: {over_str}. Try a larger adjustment."
        return f"Gen {gen_id} set to {new_mw} MW. Base grid is now clear — verify fault security with check_n1_fault."

    @tool
    def get_base_grid() -> str:
        """Get current line loadings and generator outputs. Call once at the start."""
        return get_grid_summary(_net)

    agent = create_react_agent(
        llm,
        tools=[check_n1_fault, scan_all_faults, adjust_generator, get_base_grid],
        prompt=SYSTEM_PROMPT,
    )
    return agent


def run_agent(agent, question: str) -> dict:
    try:
        result = agent.invoke(
            {"messages": [("human", question)]},
            config={"recursion_limit": 100},
        )
        import copy as _copy
        messages = list(result["messages"])
        tool_calls, final_answer = [], ""

        for msg in messages:
            # Snapshot tool_calls to avoid mutable-proxy iteration errors
            raw_tc = getattr(msg, "tool_calls", None)
            msg_tool_calls = _copy.deepcopy(list(raw_tc)) if raw_tc else []

            if msg_tool_calls:
                for tc in msg_tool_calls:
                    tool_calls.append({"tool": tc["name"], "input": tc["args"], "output": None})
            elif getattr(msg, "name", None) in ("check_n1_fault", "scan_all_faults", "adjust_generator", "get_base_grid"):
                if tool_calls:
                    tool_calls[-1]["output"] = str(msg.content)
            elif getattr(msg, "content", None) and not msg_tool_calls:
                final_answer = str(msg.content)

        return {"answer": final_answer, "tool_calls": tool_calls, "error": None}
    except Exception as e:
        return {"answer": "", "tool_calls": [], "error": str(e)}
