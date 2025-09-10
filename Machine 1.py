import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA

# ===============================
# 1. Cargar dataset
data = pd.read_csv("dataset_spam_ham.csv")

# Codificar etiquetas (ham/spam → 0/1)
le = LabelEncoder()
y = le.fit_transform(data["clase"])
X = data.drop(columns=["clase"])

# ===============================
# 2. División 70/30
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, random_state=42
)

# ===============================
# 3. Modelo
model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(X_train, y_train)

# ===============================
# 4. Predicciones
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
y_test_proba = model.predict_proba(X_test)

# ===============================
# 5. Errores y métricas
errores = {
    "Error entrenamiento (1-Exactitud)": 1 - accuracy_score(y_train, y_train_pred),
    "Error verificación (1-Exactitud)": 1 - accuracy_score(y_test, y_test_pred),
    "Pérdida Logarítmica (Log Loss)": log_loss(y_test, y_test_proba),
}
f1 = f1_score(y_test, y_test_pred, average="macro")

print("\n📊 Resultados de errores:")
for k, v in errores.items():
    print(f"{k}: {v:.4f}")
print(f"F1-Score (macro): {f1:.4f}")

# ===============================
# 6. Matriz de confusión en español
matriz = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(matriz, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicción")
plt.ylabel("Valor real")
plt.title("Matriz de Confusión")
plt.show()

# ===============================
# 7. Reporte de clasificación traducido
reporte = classification_report(y_test, y_test_pred, target_names=le.classes_, output_dict=True)
print("\n📋 Reporte de Clasificación:\n")
print(f"{'Clase':<10}{'Precisión':<12}{'Recall':<12}{'F1-Score':<12}{'Soporte':<8}")
for clase, valores in reporte.items():
    if clase in le.classes_:
        print(f"{clase:<10}{valores['precision']:<12.2f}{valores['recall']:<12.2f}{valores['f1-score']:<12.2f}{valores['support']:<8}")

# ===============================
# 8. Reducción a 2D con PCA para graficar la frontera de decisión
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Reentrenar modelo con datos reducidos
model_pca = LogisticRegression(max_iter=500, class_weight="balanced")
model_pca.fit(X_pca, y)

# Crear malla para frontera
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))
Z = model_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Gráfica con spam y ham diferenciados
plt.figure(figsize=(7, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

# Puntos del dataset con etiquetas
for i, clase in enumerate(le.classes_):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1],
                label=clase, edgecolor="k", s=80,
                marker="o" if clase == "ham" else "s",  # ham círculo, spam cuadrado
                alpha=0.8)

plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.title("Regresión Logística - Frontera de decisión (PCA)")
plt.legend(title="Clases")
plt.show()
