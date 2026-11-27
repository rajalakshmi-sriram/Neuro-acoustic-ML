import parselmouth
import numpy as np
from parselmouth.praat import call
import os
import csv

def extract_features(audio_path):
    snd = parselmouth.Sound(audio_path)

    # Pitch (F0)
    pitch = call(snd, "To Pitch", 0.0, 75, 500)
    pitch_values = pitch.selected_array['frequency']
    pitch_values = pitch_values[pitch_values != 0]

    if len(pitch_values) == 0:
        return [0]*7

    f0_mean = np.mean(pitch_values)
    f0_std = np.std(pitch_values)
    f0_var = np.var(pitch_values)
    f0_range = np.max(pitch_values) - np.min(pitch_values)

    # Jitter & Shimmer
    point_process = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

    # HNR
    harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)

    return [f0_mean, f0_std, f0_var, f0_range, jitter, shimmer, hnr]


def process_folder(folder_path, output_csv="1-results.csv"):
    output_path = os.path.join(folder_path, output_csv)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "F0_mean", "F0_std", "F0_variance", "F0_range", "Jitter", "Shimmer", "HNR"])

        for file in os.listdir(folder_path):
            if file.lower().endswith(".wav"):
                full_path = os.path.join(folder_path, file)

                try:
                    results = extract_features(full_path)
                    writer.writerow([file] + results)

                except Exception as e:
                    writer.writerow([file, f"ERROR: {str(e)}"])

    print("\nDone.")
    print(f"Results saved to: {output_path}")


folder = "/folder/path"
process_folder(folder)
