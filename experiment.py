"""Prepare experiment inputs, train fold models, and score batches with checkpoints."""

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from algorithm import HOP_LENGTH, ChordDecoder
from analysis import (
    align_frame_labels, chord_run_lengths, count_chord_transitions, read_score_csv, score_decoders, write_csv,
)
from data import SAMPLE_RATE, load_audio, read_chords, select_comp_tracks


def select_inputs(data_dir, guitar_dir, requested_scenes, track_limit, snrs):
    """Find the prepared scenes and representative GuitarSet tracks."""
    guitar_dir = (guitar_dir or data_dir / "original_data" / "GuitarSet" / "guitar").resolve()
    synthesis_dir = (data_dir / "synthesis_data").resolve()
    if not synthesis_dir.is_dir():
        raise ValueError(f"No prepared mixes under {synthesis_dir}. Run data.py first.")
    prepared_scenes = sorted(path.name for path in synthesis_dir.iterdir() if path.is_dir())
    scenes = sorted(set(requested_scenes or prepared_scenes))
    if not scenes or not set(scenes).issubset(prepared_scenes):
        raise ValueError("choose from the prepared scenes: " + ", ".join(prepared_scenes))
    available = {path.stem for path in guitar_dir.glob("*.jams")
                 if (guitar_dir / f"{path.stem}_mic.wav").is_file()}
    tracks = select_comp_tracks(available)
    # 3 fold cross-validation requires at least 3 tracks
    if len(tracks) < 3:
        raise ValueError(f"At least three paired accompaniment charts are required in {guitar_dir}.")
    if track_limit is not None and not 1 <= track_limit <= len(tracks):
        raise ValueError(f"--tracks must be between 1 and {len(tracks)}")
    evaluated = sorted(tracks)[:track_limit]
    snrs = tuple(sorted(set(snrs)))
    return guitar_dir, synthesis_dir, scenes, tracks, evaluated, snrs


# Advised by Codex
@lru_cache(maxsize=30)
def load_clean(path):
    return load_audio(path)


def prepare_folds(assignments, guitar_dir, label_scope):
    """Use three-fold cross-validation to gain estimated minimum duration and transition probability."""
    track_data, counts, lengths = {}, {}, {}
    for assignment in assignments:
        track = assignment["track_id"]
        clean_path = guitar_dir / f"{track}_mic.wav"
        # collect the statistics using the same sampling
        times = np.arange(0, load_clean(clean_path).size, HOP_LENGTH) / SAMPLE_RATE
        intervals = read_chords(guitar_dir / f"{track}.jams")
        training_reference = align_frame_labels(intervals, times)
        reference = training_reference if label_scope == "triads" else align_frame_labels(intervals, times, label_scope)
        track_data[track] = (assignment["fold"], clean_path, reference)
        counts[track] = count_chord_transitions(training_reference)
        lengths[track] = chord_run_lengths(training_reference)

    fold_models, summary = {}, []
    for fold in (1, 2, 3):
        training = [track for track in track_data if track_data[track][0] != fold]
        runs = np.concatenate([lengths[track] for track in training])
        if not runs.size:
            raise ValueError(f"Fold {fold} has no scoreable training chord segments.")
        transition_counts = sum((counts[track] for track in training), Counter())
        min_frames = max(1, int(np.quantile(runs, 0.10)))
        fold_models[fold] = transition_counts, min_frames
        summary.append(dict(fold=fold, training_tracks=len(training), held_out_tracks=len(track_data) - len(training),
                            learned_min_frames=min_frames, training_chord_segments=int(runs.size),
                            training_transition_frames=sum(transition_counts.values())))
    return track_data, fold_models, summary


def make_decoders(configurations, fold_model, lead):
    transition_counts, learned_duration = fold_model
    decoders = {}
    for name, config in configurations.items():
        options = dict(config)
        learned_transitions = options.pop("learn_transitions", False)
        use_learned_duration = options.pop("learn_duration", False)
        min_frames = options.pop("min_frames", 1)
        decoders[name] = ChordDecoder(
            **options, transition_counts=transition_counts if learned_transitions else None,
            min_frames=learned_duration if use_learned_duration else min_frames, noise_lead_samples=lead,
        )
    return decoders


def initialize_worker(track_data, fold_models, configurations, label_scope):
    global WORKER_TRACKS, WORKER_MODELS, WORKER_CONFIGS, WORKER_SCOPE, WORKER_DECODERS
    WORKER_TRACKS, WORKER_MODELS = track_data, fold_models
    WORKER_CONFIGS, WORKER_SCOPE = configurations, label_scope
    WORKER_DECODERS = {}


def score_batch(task):
    scene, snr, tracks = task
    rows = []
    for track, mixture_path in tracks:
        fold, clean_path, reference = WORKER_TRACKS[track]
        clean = load_clean(clean_path)
        audio, lead, measured_snr = clean, 0, ""
        if mixture_path is not None:
            audio = load_audio(mixture_path)
            lead = audio.size - clean.size
            if lead != 5 * SAMPLE_RATE:
                raise ValueError(f"{mixture_path} must contain the five-second lead-in and the complete track.")
            noise = audio[lead:] - clean
            measured_snr = float(10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2)))
        key = fold, lead
        if key not in WORKER_DECODERS:
            WORKER_DECODERS[key] = make_decoders(WORKER_CONFIGS, WORKER_MODELS[fold], lead)
        predictions = {name: decoder.decode(audio) for name, decoder in WORKER_DECODERS[key].items()}
        for row in score_decoders(track, snr, measured_snr, predictions, reference, WORKER_SCOPE):
            rows.append({"scene": scene, "fold": fold, **row})
    return rows


def prepare_inputs(synthesis_dir, scenes, snrs, tracks):
    tasks = [("clean", "clean", [(track, None) for track in tracks])]
    for scene in scenes:
        for snr in snrs:
            directory = synthesis_dir / scene / f"{snr:g}dB"
            sources = [(track, directory / f"{track}.wav") for track in tracks]
            missing = next((path for _, path in sources if not path.is_file()), None)
            if missing is not None:
                raise ValueError(f"Missing prepared WAV {missing}. Run data.py to generate this condition.")
            tasks.append((scene, snr, sources))
    return tasks


def checkpoint_path(directory, task):
    scene, snr, _ = task
    stem = "clean" if scene == "clean" else f"{scene}_{snr:g}dB"
    return directory / f"{stem}.csv"


def run_batches(tasks, directory, workers, initargs):
    pending = [(task, checkpoint_path(directory, task)) for task in tasks]
    pending = [(task, path) for task, path in pending if not path.is_file()]
    completed = len(tasks) - len(pending)
    print(f"{completed}/{len(tasks)} batches already saved; {len(pending)} to run.", flush=True)
    if pending:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
        started = perf_counter()
        pool = ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=initargs)
        try:
            futures = {pool.submit(score_batch, task): path for task, path in pending}
            for current, future in enumerate(as_completed(futures), 1):
                path = futures[future]
                write_csv(path, future.result())
                elapsed = perf_counter() - started
                eta = elapsed * (len(pending) - current) / current
                print(f"[{completed + current}/{len(tasks)}] {path.stem} saved; estimated {eta / 60:.1f} min remaining.",
                      flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown()
    return [row for task in tasks for row in read_score_csv(checkpoint_path(directory, task))]


def run_experiment(output_dir, guitar_dir, synthesis_dir, scenes, snrs, evaluated, assignments, configurations,
                   *, seed, label_scope, workers):
    """Run or resume the configured experiment and return the scores and runtime."""
    tasks = prepare_inputs(synthesis_dir, scenes, snrs, evaluated)
    track_data, fold_models, fold_summary = prepare_folds(assignments, guitar_dir, label_scope)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "experiment.json"
    manifest = dict(schema=2, guitar_dir=str(guitar_dir), synthesis_dir=str(synthesis_dir), scenes=scenes,
                    evaluated_tracks=evaluated, snrs=list(snrs), label_scope=label_scope,
                    fold_seed=seed, folds=assignments, methods=configurations,
                    algorithm_sha256=hashlib.sha256(Path(__file__).with_name("algorithm.py").read_bytes()).hexdigest())
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output directory belongs to a different experiment. Use a different --output-dir.")
    else:
        temporary_manifest = manifest_path.with_suffix(".tmp")
        temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary_manifest.replace(manifest_path)
    write_csv(output_dir / "folds.csv", assignments)
    write_csv(output_dir / "fold_training.csv", fold_summary)
    checkpoints = output_dir / "batches"
    checkpoints.mkdir(exist_ok=True)
    groups = ", ".join(f"{row['training_tracks']} train/{row['held_out_tracks']} test" for row in fold_summary)
    print(f"{groups}. Evaluating {len(evaluated)} charts, {len(scenes)} scenes and {len(configurations)} methods.",
          flush=True)
    started = perf_counter()
    rows = run_batches(tasks, checkpoints, workers, (track_data, fold_models, configurations, label_scope))
    expected = len(tasks) * len(evaluated) * len(configurations)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} score rows, found {len(rows)} in the checkpoints.")
    return rows, (perf_counter() - started) / 60
