"""Prepare local audio for the chord recognition project."""

import argparse
import json
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from uuid import uuid4
from zlib import crc32

from numpy import concatenate
from scipy.io import wavfile
from scipy.signal import resample_poly

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
ORIGINAL_DATA_DIR = DEFAULT_DATA_DIR / "original_data"
SYNTHESIS_DIR = DEFAULT_DATA_DIR / "synthesis_data"
SAMPLE_RATE = 16_000


def load_audio(path, sample_rate=SAMPLE_RATE):
    """Read a WAV and convert it to mono at the requested sample rate."""
    rate, samples = wavfile.read(path)
    audio = samples.astype(float)
    if samples.dtype.kind != "f":
        full_scale = 2 ** (8 * samples.itemsize - 1)
        audio /= full_scale
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != sample_rate:
        audio = resample_poly(audio, sample_rate, rate)
    return audio


def read_chords(path):
    """Read the performed chord intervals from a GuitarSet JAMS file."""
    with open(path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    _, performed = [layer for layer in metadata["annotations"] if layer["namespace"] == "chord"] # only save the performed ground truth chord
    return [(event["time"], event["time"] + event["duration"], event["value"]) for event in performed["data"]]


def scale_to_ratio(clean, noise, snr_db):
    """Scale noise to a target signal-to-noise ratio in dB."""
    signal_power = (clean ** 2).mean()
    noise_power = (noise ** 2).mean()
    gain = sqrt(signal_power / noise_power) * 10 ** (-snr_db / 20) # snr_db = 10 log_10(P_s/(g^2P_n))
    return gain * noise, gain


class MixGenerator:
    """Mix GuitarSet recordings with optional DEMAND background noise."""

    def __init__(
        self,
        root_data_dir=None,
        chord=None, chord_dir=None,  # GuitarSet
        background=None, background_dir=None,  # DEMAND
        sample_rate=SAMPLE_RATE,  
        seed=5415,  # Choose the background excerpt.
    ):
        self.root_data_dir = ORIGINAL_DATA_DIR if root_data_dir is None else Path(root_data_dir)
        self.chord = chord
        self.background = background
        self.sample_rate = sample_rate
        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2^32 - 1")
        self.seed = seed

        self.chord_path = None
        if chord is not None:
            self.chord_path = self.root_data_dir / chord_dir 

        self.background_path = None
        if background is not None:
            self.background_path = self.root_data_dir / background_dir

    def track_paths(self, chord_id=None, background_id=None):
        """Build the WAV and JAMS paths for one sample."""
        chord_wav = chord_label = None
        if self.chord_path is not None:
            if not chord_id:
                raise ValueError("Use a chord_id filename stem, without a directory")
            chord_wav = self.chord_path / f"{chord_id}_mic.wav"
            chord_label = self.chord_path / f"{chord_id}.jams"

        background_wav = None
        if self.background_path is not None:
            if not background_id:
                raise ValueError("Set background_id to the background WAV filename stem")
            background_wav = self.background_path / f"{background_id}.wav"

        return {
            "chord_wav": chord_wav,
            "chord_label": chord_label,
            "background_wav": background_wav,
        }

    def generate(self, chord_id=None, background_id=None, background_snr_db=0, *, duration_seconds=None):
        """Generate audio with a noise-only lead-in when background is enabled.

        Chord intervals are relative to the start of the guitar recording.
        """
        paths = self.track_paths(chord_id, background_id)
        clean = None
        chords = []
        if paths["chord_wav"] is not None:
            clean = load_audio(paths["chord_wav"])
            chords = read_chords(paths["chord_label"])
            mixture = clean.copy()

        # By default, background noise wav length longer than chord wav length + 5s
        music_start_sample = 0
        if paths["background_wav"] is not None:
            noise = load_audio(paths["background_wav"])
            prefix_length = 5 * self.sample_rate # noise for the starting 5 seconds for reference
            last_start = len(noise) - len(mixture)
            if last_start < prefix_length: 
                raise ValueError("Background WAV must cover the music and a 5-second lead-in")
            track_seed = crc32((chord_id or "").encode("utf-8"), self.seed)
            start = Random(track_seed).randint(prefix_length, last_start) 
            background = noise[start:start + len(mixture)]
            background, gain = scale_to_ratio(clean, background, background_snr_db)
            noise_prefix = gain * noise[start - prefix_length:start]
            mixture += background
            mixture = concatenate((noise_prefix, mixture))
            music_start_sample = prefix_length

        return {
            "clean": clean,
            "mixture": mixture,
            "sample_rate": self.sample_rate,
            "chord_intervals": chords,
            "music_start_sample": music_start_sample,
            "paths": paths,
        }


def select_comp_tracks(chord_ids):
    """Select one accompaniment take per lead sheet, rotating through players."""
    tracks_by_sheet = defaultdict(list)
    for chord_id in sorted(chord_ids):
        _, lead_sheet, mode = chord_id.split("_")
        if mode == "comp":
            tracks_by_sheet[lead_sheet].append(chord_id)
    return [
        takes[index % len(takes)]
        for index, (_, takes) in enumerate(sorted(tracks_by_sheet.items()))
    ]


def main():
    """Generate mixtures from data/original_data and save them in data/synthesis_data."""
    guitar_dir = Path("GuitarSet") / "guitar"
    noise_dir = Path("DEMAND")
    parser = argparse.ArgumentParser(description="Generate GuitarSet mixtures in data/synthesis_data.")
    parser.add_argument("--scene", type=str.upper, help="Generate one DEMAND scene instead of all scenes")
    parser.add_argument("--snr", type=float, nargs="+", default=(-5, 0, 5, 10), help="SNR values in dB")
    parser.add_argument("--chord-id", help="Generate a single track by GuitarSet ID")
    args = parser.parse_args()

    scene_ids = [wav.stem for wav in sorted((ORIGINAL_DATA_DIR / noise_dir).glob("*.wav"))]
    if not scene_ids:
        parser.error(f"No DEMAND scene WAVs in {ORIGINAL_DATA_DIR / noise_dir}")
    if args.scene:
        if args.scene not in scene_ids:
            parser.error(f"Unknown DEMAND scene: {args.scene}")
        scene_ids = [args.scene]
    if not all(isfinite(snr_db) for snr_db in args.snr):
        parser.error("SNR values must be finite")
    snrs = tuple(dict.fromkeys(args.snr))

    chord_ids = [
        wav.stem.removesuffix("_mic")
        for wav in sorted((ORIGINAL_DATA_DIR / guitar_dir).glob("*_mic.wav"))
        if wav.with_name(wav.stem.removesuffix("_mic") + ".jams").is_file()
    ]
    if args.chord_id:
        if args.chord_id not in chord_ids:
            parser.error(f"No paired WAV and JAMS files for {args.chord_id}")
        chord_ids = [args.chord_id]
    else:
        chord_ids = select_comp_tracks(chord_ids)
        if not chord_ids:
            parser.error(f"No paired accompaniment WAV and JAMS files under {ORIGINAL_DATA_DIR / guitar_dir}")

    generator = MixGenerator(
        chord="guitarset", chord_dir=guitar_dir,
        background="demand", background_dir=noise_dir,
    )
    SYNTHESIS_DIR.mkdir(exist_ok=True)
    for scene_id in scene_ids:
        scene_dir = SYNTHESIS_DIR / scene_id
        for snr_db in snrs:
            snr_label = str(snr_db or 0).removesuffix(".0")
            output_dir = scene_dir / f"{snr_label}dB"
            output_dir.mkdir(parents=True, exist_ok=True)
            # Stage in the destination so the WAV inherits its permissions.
            staged_wav = output_dir / f".mixture-{uuid4().hex}.tmp"
            try:
                for chord_id in chord_ids:
                    sample = generator.generate(chord_id, scene_id, background_snr_db=snr_db)
                    wavfile.write(staged_wav, sample["sample_rate"], sample["mixture"].astype("float32"))
                    staged_wav.replace(output_dir / f"{chord_id}.wav")
            finally:
                staged_wav.unlink(missing_ok=True)
        print(f"Saved {len(chord_ids) * len(snrs)} WAVs in {scene_dir}", flush=True)


if __name__ == "__main__":
    main()
