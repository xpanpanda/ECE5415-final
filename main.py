"""Compare chord decoders on held-out GuitarSet charts and prepared DEMAND mixes."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np

from algorithm import CHROMA_WINDOWS, DECODER_TYPES
from analysis import save_results
from data import DEFAULT_DATA_DIR
from experiment import run_experiment, select_inputs


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SNR = (-5.0, 0.0, 5.0, 10.0)

BASELINE_LABELS = {
    "framewise": "Framewise", "simple_viterbi": "Simple Viterbi", "full": "Full decoder",
}

# Experiment 1: designed vs baseline
FULL = {
    "decoder": "viterbi", "spectral_subtraction": True, "power_smoothing": True, "noise_smoothing_frames": 9,
    "extended_templates": True,
    "chroma_frames": 9, "learn_transitions": True, "learn_duration": True,
}

# Experiment 2: ablation experiments
ABLATION_LABELS = {
    "no_power_smoothing": "Without STFT power smoothing",
    "no_spectral_subtraction": "Without spectral subtraction",
    "no_chroma_smoothing": "Without Chroma smoothing",
    "no_extended_templates": "Without extended templates",
    "no_learned_transitions": "Without learned transitions",
    "no_min_duration": "Without minimum duration",
}

# Experiment args
SUITE = {
    "framewise": {"decoder": "framewise"},
    "simple_viterbi": {"decoder": "viterbi"},
    "full": FULL,
    "no_power_smoothing": dict(FULL, noise_smoothing_frames=1),
    "no_spectral_subtraction": dict(FULL, spectral_subtraction=False),
    "no_chroma_smoothing": dict(FULL, chroma_frames=1),
    "no_extended_templates": dict(FULL, extended_templates=False),
    "no_learned_transitions": dict(FULL, learn_transitions=False),
    "no_min_duration": dict(FULL, learn_duration=False),
}


def experiment_config(args):
    """Select a preset or a custom configuration from the CLI."""
    custom_options = (args.decoder, args.band_weighting, args.spectral_subtraction, args.power_smoothing_frames,
                      args.transition_table, args.extended_templates, args.chroma_frames, args.chroma_window,
                      args.min_frames, args.learn_duration)
    if all(value is None for value in custom_options):
        return SUITE, "suite"
    options = {
        "decoder": args.decoder or "viterbi",
        "band_weighting": bool(args.band_weighting),
        "spectral_subtraction": bool(args.spectral_subtraction),
        "power_smoothing": args.power_smoothing_frames is not None,
        "noise_smoothing_frames": args.power_smoothing_frames or 9,
        "learn_transitions": args.transition_table == "learned",
        "learn_duration": bool(args.learn_duration),
        "extended_templates": bool(args.extended_templates),
        "chroma_frames": args.chroma_frames or 1,
        "chroma_window": args.chroma_window or "boxcar",
        "min_frames": args.min_frames or 1,
    }
    return {"custom": options}, "custom"


# 'Training' to gain the transition probability and duration parameters
def make_folds(tracks, seed):
    """Stratify lead sheets by style and assign each sheet to one test fold."""
    by_style = defaultdict(list)
    for track in tracks:
        sheet = track.split("_")[1]
        style = "".join(character for character in sheet.split("-")[0] if character.isalpha())
        by_style[style].append((track, sheet))
    rng = Random(seed)
    assignments = []
    for style, members in sorted(by_style.items()):
        rng.shuffle(members)
        for track, sheet in members:
            assignments.append(dict(track_id=track, lead_sheet=sheet, style=style,
                                    fold=len(assignments) % 3 + 1))
    return sorted(assignments, key=lambda row: (row["fold"], row["style"], row["track_id"]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--guitar-dir", type=Path, help="override the paired GuitarSet WAV and JAMS directory")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scene", nargs="+", type=str.upper, help="evaluate these scenes (default: all prepared scenes)")
    parser.add_argument("--tracks", type=int, help="limit the number of evaluated tracks for a smoke run")
    parser.add_argument("--snr", nargs="+", type=float, default=DEFAULT_SNR, metavar="DB")
    parser.add_argument("--seed", type=int, default=5415, help="seed for the style-balanced split")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--label-scope", choices=("triads", "pitch-set"), default="triads")
    parser.add_argument("--decoder", choices=DECODER_TYPES, help="decoding rule for a custom experiment")
    parser.add_argument("--band-weighting", action=argparse.BooleanOptionalAction, default=None,
                        help="apply frequency-bin weighting")
    parser.add_argument("--spectral-subtraction", action="store_true", default=None,
                        help="subtract the noise lead-in spectrum from smoothed STFT power")
    parser.add_argument("--power-smoothing-frames", type=int, metavar="N",
                        help="smooth STFT power over N frames (default: 9 for noise preprocessing)")
    parser.add_argument("--transition-table", choices=("uniform", "learned"))
    parser.add_argument("--extended-templates", action="store_true", default=None)
    parser.add_argument("--chroma-frames", type=int, metavar="N")
    parser.add_argument("--chroma-window", choices=CHROMA_WINDOWS)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--min-frames", type=int, metavar="N")
    duration.add_argument("--learn-duration", action="store_true", default=None)
    args = parser.parse_args()
    if not np.isfinite(args.snr).all() or args.workers < 1:
        parser.error("use finite SNRs and at least one worker")
    if args.chroma_frames is not None and (args.chroma_frames < 1 or args.chroma_frames % 2 == 0):
        parser.error("--chroma-frames must be a positive odd number")
    if args.min_frames is not None and args.min_frames < 1:
        parser.error("--min-frames must be positive")
    if args.power_smoothing_frames is not None and args.power_smoothing_frames < 1:
        parser.error("--power-smoothing-frames must be positive")
    if args.band_weighting and args.spectral_subtraction:
        parser.error("choose either --band-weighting or --spectral-subtraction")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        configurations, experiment = experiment_config(args)
        guitar_dir, synthesis_dir, scenes, tracks, evaluated, snrs = select_inputs(
            args.data_dir, args.guitar_dir, args.scene, args.tracks, args.snr,
        )
        assignments = make_folds(tracks, args.seed)

        output_dir = (args.output_dir or PROJECT_DIR / "results").resolve()
        rows, elapsed_minutes = run_experiment(
            output_dir, guitar_dir, synthesis_dir, scenes, snrs, evaluated, assignments, configurations,
            seed=args.seed, label_scope=args.label_scope, workers=args.workers,
        )
    except ValueError as exc:
        parser.error(str(exc))

    save_results(
        output_dir, rows, snrs, len(evaluated), len(scenes), experiment,
        baseline_labels=BASELINE_LABELS, ablation_labels=ABLATION_LABELS,
    )
    print(f"Saved {len(rows)} score rows to {output_dir} in {elapsed_minutes:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
