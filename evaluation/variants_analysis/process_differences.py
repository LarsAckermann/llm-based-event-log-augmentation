import pm4py
import pm4py.algo.comparison.petrinet as petrinet
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib_venn import venn3
from collections import Counter
import os
from pm4py.visualization.dfg import visualizer as dfg_visualizer
import re
from prefix_suffix_plot_only_new_affixes import plot_prefix_suffix_validity as plot_affix_validity_new_affixes


def draw_dfg(log: pd.DataFrame, current_log: str):
    dfg, start_activities, end_activities = pm4py.discover_directly_follows_graph(log)
    pm4py.save_vis_dfg(dfg, start_activities, end_activities, f"./img/dfg_{current_log}.svg")
    pm4py.view_dfg(dfg, start_activities, end_activities)

def draw_petri_net(log: pd.DataFrame, current_log: str):
    net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(log)
    pm4py.save_vis_petri_net(net, initial_marking, final_marking, f"./img/petri_net_{current_log}.svg")
    pm4py.view_petri_net(net, initial_marking, final_marking, format="svg")

def calculate_usage_differences(log1: pd.DataFrame, log2: pd.DataFrame):
    net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(log1)
    return petrinet.element_usage_comparison.compare_element_usage_two_logs(net, initial_marking, final_marking, log1, log2, None)


def extract_trace_variants(log: pd.DataFrame) -> set:
    """
    Returns a set of canonical trace representations.
    A trace is represented as a tuple of activity names.
    """
    variants = set()

    grouped = log.groupby("case:concept:name")
    for _, group in grouped:
        trace = tuple(group.sort_values("time:timestamp")["concept:name"])
        variants.add(trace)

    return variants


def draw_venn(full_log, scarce_log, aug_log, current_log: str):
    # Extract trace sets
    S_full = extract_trace_variants(full_log)
    S_scarce = extract_trace_variants(scarce_log)
    S_aug = extract_trace_variants(aug_log)

    # Compute differences
    S_new = S_aug - S_scarce
    S_invalid = S_aug - S_full

    print("Number of unique traces:")
    print(f"Full: {len(S_full)}")
    print(f"Scarce: {len(S_scarce)}")
    print(f"Aug: {len(S_aug)}")
    print(f"Aug \\ Scarce (new): {len(S_new)}")
    print(f"Aug \\ Full (invalid): {len(S_invalid)}")

    # Draw Venn diagram
    plt.figure(figsize=(8, 8))
    v = venn3(
        [S_full, S_scarce, S_aug],
        set_labels=("Full", "Scarce", "Aug")
    )

    # Highlight specific regions
    # aug only (not in full, not in scarce)
    if v.get_patch_by_id("001"):
        v.get_patch_by_id("001").set_color("red")
        v.get_patch_by_id("001").set_alpha(0.7)

    # aug ∩ full but not scarce
    if v.get_patch_by_id("101"):
        v.get_patch_by_id("101").set_color("orange")
        v.get_patch_by_id("101").set_alpha(0.7)

    plt.title(f"Trace Variant Comparison – {current_log}")
    plt.tight_layout()
    plt.savefig(f"./img/venn_{current_log}.png")
    plt.show()


##### DFG overlays

def compute_dfg_edges_from_traces(trace_set: set) -> set:
    """
    Given a set of trace tuples, return the set of directly-follows edges.
    """
    edges = set()
    for trace in trace_set:
        for i in range(len(trace) - 1):
            edges.add((trace[i], trace[i + 1]))
    return edges


def overlay_dfg_differences(full_log, scarce_log, aug_log, current_log: str):
    # -------------------------
    # 1) Compute DFG edges from pandas DataFrame log
    # -------------------------
    def compute_dfg_edges_from_df(df, case_id_col='case:concept:name', activity_col='concept:name'):
        edges = set()
        # Sort by case and timestamp to ensure proper order
        df_sorted = df.sort_values([case_id_col, 'time:timestamp'])
        for case_id, trace_df in df_sorted.groupby(case_id_col):
            activities = trace_df[activity_col].tolist()
            for i in range(len(activities) - 1):
                edges.add((activities[i], activities[i + 1]))
        return edges

    edges_full = compute_dfg_edges_from_df(full_log)
    edges_scarce = compute_dfg_edges_from_df(scarce_log)
    edges_aug = compute_dfg_edges_from_df(aug_log)

    # -------------------------
    # 2) Determine edge categories
    # -------------------------
    edges_red = edges_aug - edges_full                # never seen in full log
    edges_green = (edges_aug & edges_full) - edges_scarce  # in full but not in scarce

    # -------------------------
    # 3) Discover DFG from full log
    # -------------------------
    dfg_full, start_activities, end_activities = pm4py.discover_directly_follows_graph(full_log)

    dfg_overlay = dict(dfg_full)
    for edge in edges_aug:
        if edge not in dfg_overlay:
            dfg_overlay[edge] = 1

    gviz = dfg_visualizer.apply(
        dfg_overlay,
        variant=dfg_visualizer.Variants.FREQUENCY,
        parameters={
            "start_activities": start_activities,
            "end_activities": end_activities
        }
    )

    # -------------------------
    # 4) Map activity labels -> node ids
    # -------------------------
    label_to_id = {}
    node_pattern = re.compile(r'\t(-?\d+)\s+\[label="([^"]+)"')

    for line in gviz.body:
        match = node_pattern.search(line)
        if match:
            node_id = match.group(1)
            full_label = match.group(2)
            activity_name = re.sub(r"\s*\(\d+\)$", "", full_label).strip()
            label_to_id[activity_name] = node_id

    # -------------------------
    # 5) Convert activity edges to node-id edges
    # -------------------------
    id_edges_red = set()
    id_edges_green = set()

    for a, b in edges_red:
        if a in label_to_id and b in label_to_id:
            id_edges_red.add((label_to_id[a], label_to_id[b]))

    for a, b in edges_green:
        if a in label_to_id and b in label_to_id:
            id_edges_green.add((label_to_id[a], label_to_id[b]))

    # -------------------------
    # 6) Modify Graphviz edge lines
    # -------------------------
    edge_pattern = re.compile(r'\t(-?\d+) -> (-?\d+)')
    new_body = []

    for line in gviz.body:
        match = edge_pattern.search(line)
        if match:
            src, tgt = match.group(1), match.group(2)
            edge_tuple = (src, tgt)

            if edge_tuple in id_edges_red:
                line = line.replace("]\n", ', color="red", penwidth=2]\n')
            elif edge_tuple in id_edges_green:
                line = line.replace("]\n", ', color="green", penwidth=2]\n')

        new_body.append(line)

    gviz.body = new_body

    # -------------------------
    # 7) Save and render
    # -------------------------
    output_path = f"./img/dfg_overlay_{current_log}"
    gviz.render(output_path, view=True, format="pdf")

    print("Overlay DFG created:")
    print(f"Green edges (in full, not in scarce): {len(edges_green)}")
    print(f"Red edges (not in full): {len(edges_red)}")

def overlay_dfg_differences_old(full_log, scarce_log, aug_log, current_log: str):

    os.makedirs("./img", exist_ok=True)

    # -------------------------
    # 1) Compute trace sets
    # -------------------------
    S_full = extract_trace_variants(full_log)
    S_scarce = extract_trace_variants(scarce_log)
    S_aug = extract_trace_variants(aug_log)

    S_new = S_aug - S_scarce
    S_invalid = S_aug - S_full

    edges_new = compute_dfg_edges_from_traces(S_new)
    edges_invalid = compute_dfg_edges_from_traces(S_invalid)

    # -------------------------
    # 2) Discover DFG from full
    # -------------------------
    dfg_full, start_activities, end_activities = \
        pm4py.discover_directly_follows_graph(full_log)

    dfg_overlay = dict(dfg_full)

    for edge in edges_new:
        if edge not in dfg_overlay:
            dfg_overlay[edge] = 1

    gviz = dfg_visualizer.apply(
        dfg_overlay,
        variant=dfg_visualizer.Variants.FREQUENCY,
        parameters={
            "start_activities": start_activities,
            "end_activities": end_activities
        }
    )

    # ---------------------------------------------------
    # 3) Build mapping: activity label -> node id
    # ---------------------------------------------------
    label_to_id = {}

    node_pattern = re.compile(r'\t(-?\d+)\s+\[label="([^"]+)"')

    for line in gviz.body:
        match = node_pattern.search(line)
        if match:
            node_id = match.group(1)
            full_label = match.group(2)

            # Remove trailing frequency "(1234)"
            activity_name = re.sub(r"\s*\(\d+\)$", "", full_label).strip()

            label_to_id[activity_name] = node_id

    # ---------------------------------------------------
    # 4) Convert activity edges to node-id edges
    # ---------------------------------------------------
    id_edges_new = set()
    id_edges_invalid = set()

    for a, b in edges_new:
        if a in label_to_id and b in label_to_id:
            id_edges_new.add((label_to_id[a], label_to_id[b]))

    for a, b in edges_invalid:
        if a in label_to_id and b in label_to_id:
            id_edges_invalid.add((label_to_id[a], label_to_id[b]))

    # ---------------------------------------------------
    # 5) Modify Graphviz edge lines
    # ---------------------------------------------------
    edge_pattern = re.compile(r'\t(-?\d+) -> (-?\d+)')

    new_body = []

    for line in gviz.body:
        match = edge_pattern.search(line)

        if match:
            src = match.group(1)
            tgt = match.group(2)
            edge_tuple = (src, tgt)

            if edge_tuple in id_edges_invalid:
                line = line.replace("]\n", ', color="red", penwidth=2]\n')

            elif edge_tuple in id_edges_new:
                line = line.replace("]\n", ', color="green", penwidth=2]\n')

        new_body.append(line)

    gviz.body = new_body

    # ---------------------------------------------------
    # 6) Save and render
    # ---------------------------------------------------
    output_path = f"./img/dfg_overlay_{current_log}"
    gviz.render(output_path, view=True, format="pdf")

    print("Overlay DFG created:")
    print(f"New edges (aug \\ scarce): {len(edges_new)}")
    print(f"Invalid edges (aug \\ full): {len(edges_invalid)}")

def plot_prefix_suffix_validity(full_log, scarce_log, aug_log, current_log, output_path=None):
    plot_affix_validity_new_affixes(full_log, scarce_log, aug_log, current_log, output_path)
