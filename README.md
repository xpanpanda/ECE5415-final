# Guitar Chord Recognition in Noise

Run the following commands from this project folder using Python 3.10 or newer. Install the dependencies first:

```powershell
python -m pip install -r requirements.txt
```

On the original development machine, you can replace `python` with `..\coding\.venv-ece5415\Scripts\python.exe`.

## 1. Generate Data

Original data is stored in `data/original_data/`: `GuitarSet/guitar/` contains guitar WAV files and JAMS annotations, and `DEMAND/` contains environmental noise WAV files.

```powershell
python data.py
```

This generates 2,160 mixtures from 30 guitar recordings, 18 noise environments, and 4 SNR levels (-5, 0, 5, and 10 dB). Files are saved to `data/synthesis_data/`. Each mixture starts with 5 seconds of noise only.

## 2. Run Experiments

```powershell
python -u main.py
```

This runs three-fold cross-validation for Framewise, Simple Viterbi, the full decoder, and six ablations. Results are saved to `results/`, including per-track scores (`per_track.csv`), overall results (`snr_summary.csv`), and ablation results (`ablation_summary.csv`).

## 3. Generate Plots

At the end of the experiment, `main.py` automatically calls the plotting functions in `analysis.py`; no separate command is needed. Plots are saved to `results/`:

- `accuracy_vs_snr.png`: accuracy of each method across SNR levels and on clean audio.
- `ablation_delta.png`: accuracy changes for each ablation relative to the full decoder.

