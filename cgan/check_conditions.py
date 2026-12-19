import pandas as pd

X = pd.read_csv("cgan/outputs/X_train.csv")
y = pd.read_csv("cgan/outputs/y_train.csv").values.ravel()

df = pd.DataFrame({
    "target": y,
    "uses_two_hands": X["uses_two_hands"]
})

print("REAL TRAINING HAND CONFIGURATIONS")
print(df.groupby(
    ["target", "uses_two_hands"]
).size().unstack(fill_value=0).to_string())

print("\nTotal valid combinations:",
      df.groupby(["target", "uses_two_hands"]).ngroups)