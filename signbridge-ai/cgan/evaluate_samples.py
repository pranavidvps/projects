import numpy as np
import pandas as pd

# Load real and generated samples
real = pd.read_csv("cgan/outputs/X_train.csv")
generated = pd.read_csv("cgan/outputs/generated_samples.csv")

# Coordinate columns only
coordinate_columns = [
    col for col in real.columns
    if col.startswith("left_hand_") or col.startswith("right_hand_")
]

real_coordinates = real[coordinate_columns].to_numpy()
generated_coordinates = generated.iloc[:, 2:].to_numpy()

print("\n========== DATA COMPARISON ==========")

print("\nReal data:")
print("Shape:", real_coordinates.shape)
print("Mean:", np.mean(real_coordinates))
print("Std:", np.std(real_coordinates))
print("Min:", np.min(real_coordinates))
print("Max:", np.max(real_coordinates))

print("\nGenerated data:")
print("Shape:", generated_coordinates.shape)
print("Mean:", np.mean(generated_coordinates))
print("Std:", np.std(generated_coordinates))
print("Min:", np.min(generated_coordinates))
print("Max:", np.max(generated_coordinates))

print("\n========== PER-COORDINATE COMPARISON ==========")

real_mean = np.mean(real_coordinates, axis=0)
generated_mean = np.mean(generated_coordinates, axis=0)

mean_difference = np.mean(np.abs(real_mean - generated_mean))

print("Average absolute difference between coordinate means:",
      mean_difference)

real_std = np.std(real_coordinates, axis=0)
generated_std = np.std(generated_coordinates, axis=0)

std_difference = np.mean(np.abs(real_std - generated_std))

print("Average absolute difference between coordinate standard deviations:",
      std_difference)