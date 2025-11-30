import wooldridge as wd
import statsmodels.api as sm
from tabulate import tabulate # <- IMPORTACIÓN AÑADIDA

# Dataset completo de salarios
df = wd.data('wage1')

# --- Visualización de la tabla con formato profesional ---
print("--- Visualización de una muestra de los datos ('wage1') ---")
# Seleccionamos las primeras 10 filas para mostrar
df_head = df.head(10)
# Creamos la tabla formateada
tabla_formateada = tabulate(df_head, headers='keys', tablefmt='psql', showindex=False)
print(tabla_formateada)
print("----------------------------------------------------------\\n")


# --- Inicio del análisis del modelo ---
print("Variables disponibles para el modelo:", df.columns.tolist())

# Modelo: wage = β₀ + β₁*educ + β₂*exper + ...
X = df[['educ', 'exper', 'female', 'married', 'nonwhite', 'numdep', 'south', 'construc', 'trade', 'services', 'profserv']]  # Variables independientes
y = df['wage']             # Variable dependiente

# Añadir constante (β₀)
X = sm.add_constant(X)

# Modelo MCO
modelo = sm.OLS(y, X).fit()

print("\\n=== MODELO SALARIOS COMPLETO ===")
print(modelo.summary())

# --- Predicción puntual para un perfil específico ---
# Perfil: Mujer (1), casada (1), no-blanca (1), con 16 años de educ, 10 de exper,
# 2 dependientes, no vive en el sur y trabaja en servicios profesionales.
# El orden debe ser exactamente el mismo que en las columnas de X.
nuevo_empleado = [1, 16, 10, 1, 1, 1, 2, 0, 0, 0, 0, 1]

salario_predicho = modelo.predict(nuevo_empleado)

print(f"\\n📊 PREDICCIÓN PUNTUAL:")
print(f"Perfil: Mujer, casada, no-blanca, con 16 años de educ, 10 de exper, en el sector de servicios profesionales.")
print(f"Salario predicho por hora: ${salario_predicho[0]:.2f}")
