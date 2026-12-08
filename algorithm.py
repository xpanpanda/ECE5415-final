"""Extract spectral and chroma features and decode chord sequences."""

from operator import index

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter1d
from scipy.signal import get_window

from data import SAMPLE_RATE

N_FFT = 4096
HOP_LENGTH = 512
CHROMA_WINDOWS = ("boxcar", "triang", "gaussian")
DECODER_TYPES = ("viterbi", "framewise")

NOTE_NAMES = {
    "C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
    "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11,
}
CHORD_INTERVALS = {"maj": ((0, 4, 7),), "min": ((0, 3, 7),)}
SEVENTH_INTERVALS = {"maj": ((0, 4, 7, 10), (0, 4, 7, 11)), "min": ((0, 3, 7, 10),)}
CHORD_NAMES = tuple(f"{note}:{quality}" for quality in CHORD_INTERVALS for note in NOTE_NAMES) # ("C:maj", ...)
NUM_STATES = len(CHORD_NAMES)


def STFT(x, sample_rate=SAMPLE_RATE, N=N_FFT, H=HOP_LENGTH, window_type="hann"):
    """Compute the STFT power of x with window length n and hop length h, in samples.
    Return the power spectrum, frame-center times in seconds, and frequencies in Hz.
    """
    if x.ndim != 1 or x.size == 0:
        raise ValueError("STFT requires a nonempty mono signal.")
    if sample_rate <= 0 or N < 2 or H <= 0:
        raise ValueError("STFT requires a positive sample rate and hop length, and a window length of at least 2.")
    frame_centers = np.arange(0, x.size, H)
    padded = np.pad(x, N // 2) # padding for easier FFT computation
    frames = np.empty((len(frame_centers), N), dtype=x.dtype) # x.size//H * N
    for frame_idx, start in enumerate(frame_centers):
        frames[frame_idx] = padded[start:start + N]
    weights = get_window(window_type, N, fftbins=True)
    spectrum = np.fft.rfft(frames * weights, axis=1) # along axis = 1 compute x.size//H times N-DFFT, X[i,k]
    power =  np.abs(spectrum) ** 2 # |X[i,k]|^2
    times = frame_centers / sample_rate # i
    frequencies = np.fft.rfftfreq(N, d=1 / sample_rate) # k
    return power, times, frequencies


def estimate_noise(noise, sample_rate=SAMPLE_RATE, N=N_FFT, H=HOP_LENGTH, window="hann"):
    """Average noise-only audio spectra with fully supported windows."""
    noise_power, _, _ = STFT(noise, sample_rate, N, H, window) # with padding
    frame_starts = np.arange(noise_power.shape[0]) * H - N // 2 # remove the padding influence
    interior = (frame_starts >= 0) & (frame_starts + N <= noise.size)
    if not interior.any():
        raise ValueError("The noise-only audio must contain at least one complete STFT frame.")
    return noise_power[interior].mean(axis=0) # average noise-only power over different frames


def build_template_matrix(intervals_by_quality):
    """Return one 12-dimensional 0/1 pitch-class vector and state ID per template."""
    templates = []
    states = []
    for state, chord in enumerate(CHORD_NAMES): # state is index, chord is the corresponding ""C:maj
        note, quality = chord.split(":")
        for intervals in intervals_by_quality[quality]:
            tones = [(NOTE_NAMES[note] + step) % len(NOTE_NAMES) for step in intervals]
            template = np.zeros(len(NOTE_NAMES))
            template[tones] = 1
            templates.append(template) 
            states.append(state) # for seventh chord, use state as an alignment to project to corresponding triad chord
    return np.array(templates), np.array(states) # templates size (#template, 12)


def chord_templates():
    """Return triad masks and their state IDs."""
    return build_template_matrix(CHORD_INTERVALS)


def seventh_chord_templates():
    """Return seventh-chord masks and their triad state IDs."""
    return build_template_matrix(SEVENTH_INTERVALS)


def normalize_templates(templates):
    return templates / np.sqrt(templates.sum(axis=1, keepdims=True)) # simple normalization for 0-1 matrix along 12-dimension

# Used for statistics for transition probability
def chord_transition_key(previous, current):
    """Describe a transition by chord qualities and relative root motion in the form (quality, quality, root motion)."""
    previous_root, previous_quality = previous.split(":")
    current_root, current_quality = current.split(":")
    root_motion = (NOTE_NAMES[current_root] - NOTE_NAMES[previous_root]) % len(NOTE_NAMES)
    return previous_quality, current_quality, root_motion


def build_transition_table(transition_counts=None, stay_probability=0.94):
    """Build a transition table from training counts or a fixed stay probability."""
    # Without training counts, use stay_probability for staying in the same state
    # and divide the remaining probability equally among all other states.
    if transition_counts is None:
        transitions = np.full((NUM_STATES, NUM_STATES), (1 - stay_probability) / (NUM_STATES - 1))
        np.fill_diagonal(transitions, stay_probability)
        return transitions

    # With training counts, apply add-one smoothing to all transitions, including stays.
    transitions = np.empty((NUM_STATES, NUM_STATES))
    for previous_id, previous in enumerate(CHORD_NAMES):
        for current_id, current in enumerate(CHORD_NAMES):
            key = chord_transition_key(previous, current)
            transitions[previous_id, current_id] = transition_counts.get(key, 0) + 1
    return transitions / transitions.sum(axis=1, keepdims=True) # Normalize each row over the possible next states.


def viterbi(emissions, log_transitions):
    """
    emissions[frame, state] scores the observation at that frame.
    log_transitions[previous_state, current_state] scores a single transition.
    Forward for scores for all states, choose the highest score state and then backward for the complete sequence.
    """
    frames, states = emissions.shape
    scores = emissions[0].copy() # F[0, j] = E[0, j] j\in[12]
    previous = np.empty((frames, states), dtype=np.intp) # backward
    state_indices = np.arange(states)

    for frame in range(1, frames):
        incoming = scores[:, None] + log_transitions # F[t-1, i] + L[i, j]
        previous[frame] = incoming.argmax(axis=0) # arg max_i F[t-1, i] + L[i, j]
        scores = incoming[previous[frame], state_indices] + emissions[frame] # E[t,j] + arg max_i F[t-1, i] + L[i, j]

    path = np.empty(frames, dtype=np.intp)
    path[-1] = scores.argmax()
    for frame in range(frames - 1, 0, -1):
        path[frame - 1] = previous[frame, path[frame]]
    return path


def viterbi_min_duration(emissions, log_transitions, min_frames):
    """
    emissions[frame, state] scores the observation at that frame.
    log_transitions[previous_state, current_state] scores a single transition.
    min_frames is the minimum number of consecutive frames in the same state.

    Forward for scores for all states, choose the highest score state and then backward for the complete sequence.
    """
    frames, states = emissions.shape
    min_frames = index(min_frames)
    if not 1 <= min_frames <= frames:
        raise ValueError("min_frames must be between 1 and the number of frames")
    if min_frames == 1:
        return viterbi(emissions, log_transitions)

    stay_scores = np.diag(log_transitions) # L[j, j] for staying in state j
    segment_stays = (min_frames - 1) * stay_scores # (D - 1) * L[j, j] within a D-frame run
    prefix = np.vstack((np.zeros(states), emissions.cumsum(axis=0, dtype=float))) # P(t, j) = \sum_{u=0}^t E[u, j] 
    segment_emissions = prefix[min_frames:] - prefix[:-min_frames] # \sum_{u=t-D+1}^t E[u, j] = P(t, j) - P(t-D+1, j)
    
    scores = np.full((frames, states), -np.inf)
    scores[min_frames - 1] = segment_emissions[0] + segment_stays # F[D-1, j] = \sum_{u=t-D+1}^t E[u, j] + (D-1)L[j, j] else -infty for t!=j
    state_indices = np.arange(states) # column indices for the current states
    previous = np.full((frames, states), -1, dtype=np.intp)

    switch_scores = log_transitions.astype(float)
    np.fill_diagonal(switch_scores, -np.inf) # only allow switches between different states

    for frame in range(min_frames, frames):
        # switch to other chord
        previous_end = frame - min_frames
        incoming = np.broadcast_to(scores[previous_end].reshape(states, 1), (states, states)) + switch_scores # F[t-D, i] + L[i, j] 
        previous_states = incoming.argmax(axis=0)
        switch = incoming[previous_states, state_indices] + segment_emissions[previous_end + 1] + segment_stays # max_i {F[t-D, i] + L[i, j]} + \sum_{u=t-D+1}^t E[u, j] + (D-1)L[j, j] 
        # extend the current chord
        extend = scores[frame - 1] + stay_scores + emissions[frame] # F[t-1, j] + L[j, j] +E[t, j]
        # max {switch, extend}
        switched = switch > extend
        scores[frame] = np.where(switched, switch, extend)
        previous[frame, switched] = previous_states[switched]

    path = np.empty(frames, dtype=np.intp)
    frame = frames - 1
    state = scores[frame].argmax()
    if scores[frame, state] == -np.inf:
        raise ValueError("No path satisfies the transitions and minimum duration")
    while frame >= min_frames:
        previous_state = previous[frame, state]
        if previous_state == -1:
            path[frame] = state
            frame -= 1
        else:
            path[frame - min_frames + 1:frame + 1] = state
            frame -= min_frames
            state = previous_state
    path[:frame + 1] = state
    return path


def safe_ratio(numerator, denominator):
    """Divide nonnegative arrays, using zero at a zero denominator."""
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


class ChordDecoder:
    """Decode chord labels from a mono waveform at the configured sample rate."""

    def __init__(self, decoder="viterbi", min_frames=1, sample_rate=SAMPLE_RATE, n_fft=N_FFT,
                 hop_length=HOP_LENGTH, stft_window="hann", chroma_frames=1, chroma_window="boxcar",
                 extended_templates=False, stay_probability=0.94, transition_counts=None,
                 emission_scale=14.0, noise_lead_samples=0, noise_smoothing_frames=9,
                 frequency_range=(75.0, 2200.0), band_weighting=False, spectral_subtraction=False,
                 power_smoothing=False):
        if decoder not in DECODER_TYPES:
            raise ValueError(f"decoder must be one of {DECODER_TYPES}")
        if band_weighting and spectral_subtraction:
            raise ValueError("Choose either band weighting or spectral subtraction")
        self.decoder = decoder
        self.band_weighting = band_weighting
        self.spectral_subtraction = spectral_subtraction
        self.power_smoothing = power_smoothing or spectral_subtraction
        self.min_frames = index(min_frames)
        if self.min_frames < 1:
            raise ValueError("min_frames must be positive")

        self.sample_rate = sample_rate
        self.n_fft = index(n_fft)
        self.hop_length = index(hop_length)
        self.stft_window = stft_window
        if self.sample_rate <= 0 or self.n_fft < 2 or self.hop_length <= 0:
            raise ValueError("Use a positive sample rate and hop length and an FFT length of at least 2.")
        self.noise_lead_samples = index(noise_lead_samples)
        self.noise_smoothing_frames = index(noise_smoothing_frames)
        if self.noise_lead_samples < 0 or self.noise_smoothing_frames < 1:
            raise ValueError("Use a nonnegative noise lead-in and a positive noise smoothing width.")

        templates, states = chord_templates()
        self.triad_templates = normalize_templates(templates), states
        self.seventh_templates = None
        if extended_templates:
            templates, states = seventh_chord_templates()
            self.seventh_templates = normalize_templates(templates), states

        # design the smooth windows
        self.chroma_frames = index(chroma_frames)
        if self.chroma_frames < 1 or self.chroma_frames % 2 == 0:
            raise ValueError("chroma_frames must be a positive odd number")
        if chroma_window not in CHROMA_WINDOWS:
            raise ValueError(f"chroma_window must be one of {CHROMA_WINDOWS}")

        # boxcar/triangle/gaussian windows
        self.chroma_weights = None
        if chroma_window != "boxcar" and self.chroma_frames > 1:
            window = chroma_window
            if chroma_window == "gaussian":
                window = ("gaussian", self.chroma_frames / 6)
            weights = get_window(window, self.chroma_frames, fftbins=False) # for both triangle and gaussian
            self.chroma_weights = weights / weights.sum()

        # frequency to note
        frequencies = np.fft.rfftfreq(self.n_fft, d=1 / self.sample_rate)
        low, high = frequency_range
        self.note_bins = (frequencies >= low) & (frequencies <= high) & (frequencies > 0)
        if not self.note_bins.any():
            raise ValueError("frequency_range must contain at least one positive FFT frequency.")
        midi = np.rint(69.0 + 12.0 * np.log2(frequencies[self.note_bins] / 440.0)).astype(int) # (#frequencies, )
        self.pitch_map = np.eye(12)[midi % 12] # (#frequencies, 12)

        # (hyper)parameter in Viterbi
        self.emission_scale = emission_scale
        self.log_transitions = np.log(build_transition_table(transition_counts, stay_probability))
        

    def power_to_chroma(self, note_bin_power):
        """Sum power in the selected frequency bins by pitch class for each frame."""
        return note_bin_power @ self.pitch_map

    def score_chords(self, note_bin_power):
        """Return the chord raw similarity matrix scores"""
        chroma = self.power_to_chroma(note_bin_power)
        if self.chroma_weights is not None: # triangle/gaussian
            chroma = correlate1d(chroma, self.chroma_weights, axis=0, mode="nearest")
        elif self.chroma_frames > 1: # boxcar
            chroma = uniform_filter1d(chroma, size=self.chroma_frames, axis=0, mode="nearest")
        unit_chroma = safe_ratio(chroma, np.linalg.norm(chroma, axis=1, keepdims=True)) #normalization
        templates, _ = self.triad_templates
        # two normalized inner product = cosine similarity
        scores = unit_chroma @ templates.T # (#frames, 24)
        if self.seventh_templates is not None:
            templates, states = self.seventh_templates
            seventh_scores = unit_chroma @ templates.T
            for column, state in enumerate(states):
                scores[:, state] = np.maximum(scores[:, state], seventh_scores[:, column])
        return scores

    def preprocess_power(self, note_power, noise_profile):
        """Smooth and noise spectrum subtraction to the mixed STFT power."""
        if noise_profile is None and not self.power_smoothing:
            return note_power
        smoothed_power = uniform_filter1d(note_power, size=self.noise_smoothing_frames, axis=0, mode="nearest")
        if noise_profile is None:
            return smoothed_power
        signal_power = np.maximum(smoothed_power - noise_profile[self.note_bins], 0.0)
        if self.band_weighting:
            band_weights = safe_ratio(signal_power, smoothed_power)
            return note_power * band_weights
        return signal_power

    def decode(self, audio):
        """Decode the music according to the algorithm."""
        audio = np.asarray(audio)
        if audio.ndim != 1 or audio.size <= self.noise_lead_samples:
            raise ValueError("Decode requires a mono waveform with samples after the noise lead-in.")
        start = self.noise_lead_samples
        stft_params = (self.sample_rate, self.n_fft, self.hop_length, self.stft_window)
        power, _, _ = STFT(audio[start:], *stft_params)
        note_power = power[:, self.note_bins]
        noise_profile = None
        if start and (self.band_weighting or self.spectral_subtraction):
            noise_profile = estimate_noise(audio[:start], *stft_params)

        note_power = self.preprocess_power(note_power, noise_profile)
        emissions = self.emission_scale * self.score_chords(note_power)
        if self.decoder == "framewise":
            return emissions.argmax(axis=1)
        return viterbi_min_duration(emissions, self.log_transitions, self.min_frames)


