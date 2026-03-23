import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.ticker import MaxNLocator
import seaborn as sns

# ---------------------------------------------------------
# Helper: Extract trace variants as ordered tuples
# ---------------------------------------------------------
def extract_trace_variants(log):
    variants = set()
    grouped = log.groupby("case:concept:name")

    for _, group in grouped:
        trace = tuple(group.sort_values("time:timestamp")["concept:name"])
        variants.add(trace)

    return variants


# ---------------------------------------------------------
# Compute prefix/suffix buckets
# ONLY for new prefixes/suffixes (aug prefixes \ scarce prefixes and aug suffixes \ scarce suffixes)
# ---------------------------------------------------------
def compute_prefix_suffix_buckets_exclusive(full_log, scarce_log, aug_log):
    """
    Compute prefix/suffix stats for augmented traces, excluding any prefixes/suffixes
    that are already contained in scarce_log.
    
    Returns:
        prefix_stats[length] = [valid_count, invalid_count]
        suffix_stats[length] = [valid_count, invalid_count]
    """

    # Extract trace variants
    S_full = extract_trace_variants(full_log)
    S_scarce = extract_trace_variants(scarce_log)
    S_aug = extract_trace_variants(aug_log)

    # Precompute all prefixes and suffixes from full log
    full_prefixes = set()
    full_suffixes = set()
    for trace in S_full:
        for l in range(1, len(trace) + 1):
            full_prefixes.add(trace[:l])
            full_suffixes.add(trace[-l:])

    # Precompute all prefixes and suffixes from scarce log
    scarce_prefixes = set()
    scarce_suffixes = set()
    for trace in S_scarce:
        for l in range(1, len(trace) + 1):
            scarce_prefixes.add(trace[:l])
            scarce_suffixes.add(trace[-l:])

    prefix_stats = defaultdict(lambda: [0, 0])  # [valid, invalid]
    suffix_stats = defaultdict(lambda: [0, 0])

    # Evaluate all traces in augmented log
    overall_prefix_count = 0
    overall_suffix_count = 0
    for trace in S_aug:
        for l in range(1, len(trace) + 1):
            prefix = trace[:l]
            suffix = trace[-l:]

            # Count validity
            if prefix in scarce_prefixes:
                pass  # Already in scarce, skip
            else: 
                if prefix in full_prefixes:
                    prefix_stats[l][0] += 1
                else:
                    prefix_stats[l][1] += 1
                overall_prefix_count += 1

            if suffix in scarce_suffixes:
                pass  # Already in scarce, skip
            else:
                if suffix in full_suffixes:
                    suffix_stats[l][0] += 1
                else:
                    suffix_stats[l][1] += 1
                overall_suffix_count += 1

    return prefix_stats, suffix_stats



# ---------------------------------------------------------
# Plot stacked bar chart
# ---------------------------------------------------------
def _plot_bucket_chart_separate(stats_prefix, stats_suffix, title, current_log, output_path=None):

    sns.reset_defaults()
    sns.set_theme(style=None)

    """
    Plots stacked bars separately for prefixes and suffixes.
    Each x-tick corresponds to a trace length.
    """
    lengths_prefix = sorted(stats_prefix.keys())
    lengths_suffix = sorted(stats_suffix.keys())

    # Data for bars
    valid_prefix = [stats_prefix[l][0] for l in lengths_prefix]
    invalid_prefix = [stats_prefix[l][1] for l in lengths_prefix]

    valid_suffix = [stats_suffix[l][0] for l in lengths_suffix]
    invalid_suffix = [stats_suffix[l][1] for l in lengths_suffix]

    # Setup figure
    plt.figure(figsize=(16, 7))

    # Bar width and positions
    bar_width = 0.35
    x_prefix = [l - bar_width / 2 for l in lengths_prefix]
    x_suffix = [l + bar_width / 2 for l in lengths_suffix]

    # # Plot prefix bars
    # plt.bar(x_prefix, valid_prefix, width=bar_width, color=valid_pref_color, label="Valid Prefix")
    # plt.bar(x_prefix, invalid_prefix, bottom=valid_prefix, width=bar_width, color=invalid_pref_color, label="Invalid Prefix")

    # # Plot suffix bars
    # plt.bar(x_suffix, valid_suffix, width=bar_width, color=valid_suff_color, label="Valid Suffix")
    # plt.bar(x_suffix, invalid_suffix, bottom=valid_suffix, width=bar_width, color=invalid_suff_color, label="Invalid Suffix")

    plt.bar(x_prefix, valid_prefix, width=bar_width, label="Valid Prefix")
    plt.bar(x_prefix, invalid_prefix, bottom=valid_prefix, width=bar_width, label="Invalid Prefix")

    # Plot suffix bars
    plt.bar(x_suffix, valid_suffix, width=bar_width, label="Valid Suffix")
    plt.bar(x_suffix, invalid_suffix, bottom=valid_suffix, width=bar_width, label="Invalid Suffix")


    # Add labels inside bars
    for i, l in enumerate(lengths_prefix):
        total = valid_prefix[i] + invalid_prefix[i]
        if total == 0:
            continue
        rel_valid = round(valid_prefix[i] / total, 2)
        rel_invalid = round(invalid_prefix[i] / total, 2)

        if valid_prefix[i] > 0:
            plt.text(x_prefix[i], valid_prefix[i] / 2, f"{valid_prefix[i]} ({rel_valid})",
                     ha="center", va="center", fontsize=10, fontweight="bold", color="white", rotation=90)
        if invalid_prefix[i] > 0:
            plt.text(x_prefix[i], valid_prefix[i] + invalid_prefix[i] / 2, f"{invalid_prefix[i]} ({rel_invalid})",
                     ha="center", va="center", fontsize=10, fontweight="bold", color="white", rotation=90)

    for i, l in enumerate(lengths_suffix):
        total = valid_suffix[i] + invalid_suffix[i]
        if total == 0:
            continue
        rel_valid = round(valid_suffix[i] / total, 2)
        rel_invalid = round(invalid_suffix[i] / total, 2)

        if valid_suffix[i] > 0:
            plt.text(x_suffix[i], valid_suffix[i] / 2, f"{valid_suffix[i]} ({rel_valid})",
                     ha="center", va="center", fontsize=10, fontweight="bold", color="white", rotation=90)
        if invalid_suffix[i] > 0:
            plt.text(x_suffix[i], valid_suffix[i] + invalid_suffix[i] / 2, f"{invalid_suffix[i]} ({rel_invalid})",
                     ha="center", va="center", fontsize=10, fontweight="bold", color="white", rotation=90)

    # Making it more compact:
    # fig, ax = plt.subplots(figsize=(7, 4))
    # plt.tight_layout(pad=0.4)

    plt.xlabel("Prefix/Suffix Length")
    plt.ylabel("Number of Trace Fragments")
    title = title.replace("_", " ")
    plt.title(title)
    plt.legend() 
    # Force y-axis ticks to integer values
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    if output_path:
        plt.savefig(f"{output_path}/prefix_suffix_validity_new_affixes_{current_log}.pdf")
    plt.show()



# ---------------------------------------------------------
# Public function callable from main file
# ---------------------------------------------------------
def plot_prefix_suffix_validity(full_log, scarce_log, aug_log, current_log, output_path=None):
    prefix_stats, suffix_stats = compute_prefix_suffix_buckets_exclusive(
        full_log, scarce_log, aug_log
    )
    _plot_bucket_chart_separate(
        prefix_stats,
        suffix_stats,
        f"Prefix and Suffix Validity (for new traces) – {current_log}",
        current_log,
        output_path
    )
