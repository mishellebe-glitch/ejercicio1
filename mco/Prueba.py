# Modelo: log(wage) = f(educ, exper, tenure, female...)
import wooldridge as wd
import statsmodels.api as sm
from tabulate import tabulate
import numpy as np  # <-- AÑADIDO para la transformación exponencial

# Imprimir la descripción del dataset
print(wd.data('wage1', description=True))

# Dataset completo de salarios
df = wd.data('wage1')

# --- Visualización de la tabla con formato profesional ---
print("--- Visualización de una muestra de los datos ('wage1') ---")
df_head = df.head(10)
tabla_formateada = tabulate(df_head, headers='keys', tablefmt='psql', showindex=False)
print(tabla_formateada)
print("----------------------------------------------------------\\n")


# --- Inicio del análisis del modelo ---
print("Variables disponibles para el modelo:", df.columns.tolist())

# Modelo: log(wage) = β₀ + β₁*educ + ...
y = df['lwage']  # <-- Usamos el logaritmo del salario

# Variables independientes para el modelo
X = df[['educ', 'exper', 'tenure', 'female', 'married',
        'south', 'west', 'northcen', 'profocc', 'clerocc']]

# Añadir constante (β₀)
X = sm.add_constant(X)

# Modelo MCO
modelo = sm.OLS(y, X).fit()

print("\\n=== MODELO MEJORADO CON LOG(WAGE) ===")
print(modelo.summary())

# --- Predicción puntual para un perfil específico ---
# Perfil: educ=10, exper=14, tenure=2, female=1, married=1, south=0, west=1, northcen=0, profocc=1, clerocc=0
# El primer '1' es para la constante que añadimos con add_constant()
nuevo_empleado = [1, 10, 14, 2, 1, 1, 0, 1, 0, 1, 0]
log_salario_predicho = modelo.predict(nuevo_empleado)
salario_real_predicho = np.exp(log_salario_predicho) # <-- Convertimos el log(salario) a salario en dólares

print(f"\\n📊 PREDICCIÓN PUNTUAL:")
print(f"Perfil: 10 años de educ, 14 de exper, mujer, casada, en el oeste, con ocupación profesional.")
print(f"Logaritmo del salario predicho: {log_salario_predicho[0]:.4f}")
print(f"Salario REAL predicho por hora: ${salario_real_predicho[0]:.2f}")

print("\\n--- INTERPRETACIÓN DEL NUEVO MODELO ---")
print("El modelo ahora usa 'lwage', por lo que los coeficientes se interpretan como porcentajes.")
print("Ej: Un coeficiente de 0.08 en 'educ' significa que cada año de educación aumenta el salario en un 8%.")
print(f"R² ajustado = {modelo.rsquared_adj:.3f}: El modelo explica aproximadamente el {modelo.rsquared_adj:.1%} de la variabilidad en el LOGARITMO de los salarios.")
