"""Score chord predictions and save experiment summaries and figures."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
import numpy as np
from mir_eval import chord

from algorithm import CHORD_NAMES, NOTE_NAMES, chord_templates, chord_transition_key

matplotlib.use("Agg")
from matplotlib import pyplot as plt


CHORD_IDS = {name: index for index, name in enumerate(CHORD_NAMES)}
CHORD_ROOTS = np.array([NOTE_NAMES[name.partition(":")[0]] for name in CHORD_NAMES])
NOTE_NAME_BY_NUMBER = {number: name for name, number in NOTE_NAMES.items()}
PITCH_BITS = 1 << np.arange(len(NOTE_NAMES))
TRIAD_MASKS, _ = chord_templates()
TEMPLATE_PITCH_SETS = TRIAD_MASKS @ PITCH_BITS


def reference_label_id(label, label_scope):
    """Encode a JAMS label in the same representation used to score predictions."""
    if label == chord.X_CHORD:
        return -1
    if label_scope == "pitch-set":
        root, intervals, _ = chord.encode(label, reduce_extended_chords=True)
        return np.roll(intervals, root) @ PITCH_BITS

    if label == chord.NO_CHORD:
        return -1
    label = label.partition("/")[0]
    root, intervals, _ = chord.encode(label)
    _, quality, _, _ = chord.split(label)
    if quality in ("dim", "dim7", "hdim7", "aug") or intervals[3] == intervals[4]:
        return -1
    quality = "maj" if intervals[4] else "min"
    return CHORD_IDS[f"{NOTE_NAME_BY_NUMBER[root]}:{quality}"]


def align_frame_labels(chord_intervals, frame_times, label_scope="triads"):
    """Place annotation IDs on frame centers measured from the start of the music."""
    reference = np.full(len(frame_times), -1, dtype=np.intp)
    for start, stop, label in chord_intervals:
        inside = (frame_times >= start) & (frame_times < stop)
        reference[inside] = reference_label_id(label, label_scope)
    return reference


def count_chord_transitions(reference):
    """Count stays and switches between adjacent, scoreable triad frames."""
    counts = Counter()
    for previous, current in zip(reference, reference[1:]):
        if previous >= 0 and current >= 0:
            key = chord_transition_key(CHORD_NAMES[previous], CHORD_NAMES[current])
            counts[key] += 1
    return counts


def chord_run_lengths(reference):
    """Measure each continuous scoreable chord in frames."""
    edges = np.r_[0, np.flatnonzero(reference[1:] != reference[:-1]) + 1, len(reference)]
    return np.diff(edges)[reference[edges[:-1]] >= 0]


def score_decoders(track_id, condition, measured_snr, predictions, reference, label_scope="triads"):
    mask = reference >= 0
    evaluated = int(mask.sum())
    if not evaluated:
        raise ValueError(f"{track_id} has no supported GuitarSet chord labels")
    scored_reference = reference[mask]
    for method, predicted in predictions.items():
        if predicted.shape != reference.shape:
            raise ValueError(f"{track_id}: {method} predictions and reference must share the same frames")
        scored_prediction = predicted[mask]
        if label_scope == "pitch-set":
            scored_prediction = TEMPLATE_PITCH_SETS[scored_prediction]
        correct = int(np.count_nonzero(scored_prediction == scored_reference))
        row = {
            "track_id": track_id,
            "snr_db": condition,
            "measured_snr_db": measured_snr,
            "method": method,
            "correct_frames": correct,
            "evaluated_frames": evaluated,
            "total_frames": len(reference),
            "accuracy": correct / evaluated,
        }
        if label_scope == "triads":
            correct_roots = int(np.count_nonzero(CHORD_ROOTS[scored_prediction] == CHORD_ROOTS[scored_reference]))
            row["correct_root_frames"] = correct_roots
            row["root_accuracy"] = correct_roots / evaluated
        yield row


def summarize(rows, conditions):
    methods = tuple(dict.fromkeys(row["method"] for row in rows))
    for condition in conditions:
        for method in methods:
            trials = [row for row in rows if row["snr_db"] == condition and row["method"] == method]
            correct = sum(row["correct_frames"] for row in trials)
            evaluated = sum(row["evaluated_frames"] for row in trials)
            total = sum(row["total_frames"] for row in trials)
            row = {
                "snr_db": condition,
                "method": method,
                "tracks": len(trials),
                "correct_frames": correct,
                "evaluated_frames": evaluated,
                "total_frames": total,
                "coverage": evaluated / total,
                "accuracy": correct / evaluated,
            }
            if "correct_root_frames" in trials[0]:
                correct_roots = sum(trial["correct_root_frames"] for trial in trials)
                row["correct_root_frames"] = correct_roots
                row["root_accuracy"] = correct_roots / evaluated
            yield row


def write_csv(path, rows):
    with NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def read_score_csv(path):
    """Restore numeric score fields from a saved experiment batch."""
    integer_fields = ("fold", "correct_frames", "evaluated_frames", "total_frames", "correct_root_frames")
    float_fields = ("snr_db", "measured_snr_db", "accuracy", "root_accuracy")
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for field in integer_fields:
                if field in row:
                    row[field] = int(row[field])
            for field in float_fields:
                if field in row and row[field] not in ("", "clean"):
                    row[field] = float(row[field])
            yield row


def summarize_experiment(rows, group_fields=()):
    """Summarize matched tests by SNR and optional scene or fold."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    for group, trials in groups.items():
        metadata = dict(zip(group_fields, group))
        conditions = tuple(dict.fromkeys(row["snr_db"] for row in trials))
        summaries = list(summarize(trials, conditions))
        full_scores = {row["snr_db"]: row["accuracy"] for row in summaries if row["method"] == "full"}
        track_counts = defaultdict(set)
        for row in trials:
            track_counts[row["snr_db"], row["method"]].add(row["track_id"])
        for row in summaries:
            key = row["snr_db"], row["method"]
            mixtures = row.pop("tracks")
            result = {**metadata, **row, "tracks": len(track_counts[key]), "recordings": mixtures}
            if full_scores:
                result["delta_vs_full_pp"] = 100 * (row["accuracy"] - full_scores[row["snr_db"]])
            yield result


def plot_accuracy(path, summary, snrs, track_count, method_labels,
                  title="Chord decoding under subway noise"):
    values = {(row["snr_db"], row["method"]): 100 * row["accuracy"] for row in summary}
    methods = tuple(dict.fromkeys(row["method"] for row in summary))
    fig, (noisy, clean) = plt.subplots(
        1, 2, figsize=(9, 5.6), sharey=True, gridspec_kw={"width_ratios": [5, 1]}, layout="constrained"
    )
    colors = ("#687783", "#2a65a1", "#378560", "#b76622", "#8a3993", "#a84055", "#18778a")
    markers = ("o", "s", "^", "D", "P", "v", "X")
    styles = dict(zip(method_labels, zip(colors, markers)))
    for method in methods:
        color, marker = styles[method]
        noisy.plot(snrs, [values[snr, method] for snr in snrs], marker=marker, color=color,
                   linewidth=2, markersize=6, label=method_labels[method])
        clean.scatter(0, values["clean", method], c=color, marker=marker, s=38)
    clean.set(xlim=(-0.6, 0.6), xticks=[0], xticklabels=["Clean"])
    noisy.set(xlabel="Mixture SNR (dB)", ylabel="Chord accuracy (%)", xticks=snrs)
    # Use labeled five-point ticks so the differences between Viterbi variants are visible.
    lower = max(0, 5 * math.floor((min(values.values()) - 2) / 5))
    upper = min(100, 5 * math.ceil((max(values.values()) + 2) / 5))
    noisy.set(ylim=(lower, upper), yticks=np.arange(lower, upper + 1, 5))
    for axes in (noisy, clean):
        axes.grid(axis="y", color="#dce1e6", linewidth=0.8)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
    tracks_label = "track" if track_count == 1 else "tracks"
    fig.suptitle(f"{title}\nGuitarSet + DEMAND · {track_count} {tracks_label}",
                 fontweight="bold")
    handles, labels = noisy.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_ablation(path, summary, snrs, labels):
    """Show the accuracy change from removing each component."""
    methods = tuple(labels)
    conditions = (*snrs, "clean")
    delta = {(row["method"], row["snr_db"]): row["delta_vs_full_pp"] for row in summary}
    values = np.array([[delta[method, condition] for condition in conditions] for method in methods])
    limit = max(1, float(np.abs(values).max()))
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    heatmap = ax.imshow(values, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(conditions)), [f"{snr:g} dB" for snr in snrs] + ["Clean"])
    ax.set_yticks(range(len(methods)), [labels[method] for method in methods])
    ax.set_title("Ablation results relative to the full decoder")
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        ax.text(column, row, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > .59 * limit else "#191919")
    fig.colorbar(heatmap, ax=ax, label="Accuracy change (percentage points)")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def save_results(output_dir, rows, snrs, track_count, scene_count, experiment,
                 *, baseline_labels, ablation_labels):
    """Write the score tables and plots for the selected comparison."""
    summary = list(summarize_experiment(rows))
    scene_summary = list(summarize_experiment(rows, ("scene",)))
    write_csv(output_dir / "per_track.csv", rows)
    write_csv(output_dir / "snr_summary.csv", summary)
    write_csv(output_dir / "scene_summary.csv", scene_summary)
    write_csv(output_dir / "fold_summary.csv", list(summarize_experiment(rows, ("fold",))))
    title = f"Chord decoding across {scene_count} DEMAND noise scenes"
    if experiment == "suite":
        baselines = [row for row in summary if row["method"] in baseline_labels]
        ablations = [row for row in summary if row["method"] == "full" or row["method"] in ablation_labels]
        write_csv(output_dir / "baseline_summary.csv", baselines)
        write_csv(output_dir / "ablation_summary.csv", ablations)
        plot_accuracy(output_dir / "accuracy_vs_snr.png", baselines, snrs, track_count, baseline_labels, title)
        plot_ablation(output_dir / "ablation_delta.png", ablations, snrs, ablation_labels)
    else:
        plot_accuracy(output_dir / "accuracy_vs_snr.png", summary, snrs, track_count, {"custom": "Custom configuration"}, title)
