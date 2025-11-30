# Modelo: log(wage) = f(educ, exper, tenure, female...)
import wooldridge as wd
import statsmodels.api as sm
from tabulate import tabulate # <- IMPORTACIÓN AÑADIDA

# Imprimir la descripción del dataset
print(wd.data('wage1', description=True))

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

# Modelo: wage = β₀ + β₁*educ + β₂*exper + ε
# Modelo: log(wage) = f(educ, exper, tenure, female...)
y = df['lwage']  # <-- CAMBIO A LOGARITMO

# Añadimos las variables más potentes, incluyendo los términos al cuadrado
X = df[['educ', 'exper', 'expersq', 'tenure', 'tenursq', 'female', 'married',
        'south', 'west', 'northcen', 'profocc', 'clerocc']]

# Añadir constante (β₀)
X = sm.add_constant(X)

# Modelo MCO
modelo = sm.OLS(y, X).fit()

print("\\n=== MODELO MEJORADO CON LOG(WAGE) Y TÉRMINOS CUADRÁTICOS ===")
print(modelo.summary())

