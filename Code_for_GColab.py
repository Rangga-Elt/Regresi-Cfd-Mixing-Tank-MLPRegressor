import io
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load Data
uploaded = files.upload()
file_name = next(iter(uploaded))
if file_name.endswith('.csv'):
    df = pd.read_csv(io.BytesIO(uploaded[file_name]))
elif file_name.endswith('.xlsx'):
    df = pd.read_excel(io.BytesIO(uploaded[file_name]))
else:
    print("Format File Tidak Mendukung. Pastikan CSV atau XLSX.")

# 2. EDA
# a. Periksa dan Tampilkan Baris Keberapa yang ada Nilai Kosong pada setiap kolom
print("\nDetail posisi nilai kosong (baris, kolom):")
for col in df.columns:
    null_rows = df[df[col].isnull()].index.tolist()
    if null_rows:
        print(f"Kolom '{col}' memiliki nilai kosong di baris: {null_rows}")

# 3. Preprocessing
# a. Hapus Kolom Pertama
df = df.drop(df.columns[0], axis=1)

# b. Pisahkan fitur dan target
X = df.drop('Y', axis=1)
y = df['Y']

# c. Tentukan fitur biner dan non-biner
binary_cols = ['X12', 'X13']
non_binary_cols = [col for col in X.columns if col not in binary_cols]

# d. Scaling hanya fitur non-biner
preprocessor = ColumnTransformer([
    ('scaler', StandardScaler(), non_binary_cols),
    ('passthrough', 'passthrough', binary_cols)
])

# e. Pipeline: preprocessing dan MLP
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('mlp', MLPRegressor(hidden_layer_sizes=(500, 300, 200, 100),
                         alpha=0.0005,
                         tol=0.00001,
                         max_iter=1000,
                         learning_rate_init=0.0001,
                         batch_size='auto',
                         activation='relu',
                         solver='adam',
                         shuffle=True,
                         early_stopping=True,
                         validation_fraction=0.1,
                         n_iter_no_change=20,
                         random_state=42,
                         warm_start=False,
                         verbose=False))
                      ])

# 4. Transformasi log
y_log = np.log1p(y)

# 5. Split data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# 6. Prediksi hasil log
y_pred_log = pipeline.predict(X_test)

# 7. Invers transformasi prediksi
y_pred = np.expm1(y_pred_log)

# 8. Invers transformasi y_test juga buat evaluasi asli
y_test_actual = np.expm1(y_test)

# 9. Evaluasi
mae = mean_absolute_error(y_test_actual, y_pred)
mse = mean_squared_error(y_test_actual, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_actual, y_pred)

print(f"MAE       = {mae:.4f}")
print(f"MSE       = {mse:.4f}")
print(f"RMSE      = {rmse:.4f}")
print(f"R2 SCORE  = {r2:.4f}")


# 10. Plot Actual vs Predicted
plt.figure(figsize=(4, 4))
plt.scatter(y_test_actual, y_pred, color='blue', alpha=0.6, label='Predicted vs Actual')
plt.plot([y_test_actual.min(), y_test_actual.max()],
         [y_test_actual.min(), y_test_actual.max()],
         color='red', linestyle='--', linewidth=2, label='Perfect Prediction')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.axis('equal')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
