# Protocolo E0–E2 (`post_informe_e0_e2_v1`) — listo para congelar; NO congelado hasta que la autora versione la declaración; NO autorizado

Rama `exp/optimizacion-post-informe`. Fase **exploratoria posterior al informe entregado**; no confirmatoria. Mapeo v2; partición provisional `phash_le8_v1` (post hoc, ya utilizada en investigaciones anteriores, sin validación humana, no equivale a separación por paciente); solo desarrollo; test cerrado; D-060, R8 y la investigación original sin cambios. Conformidad del asesor: PENDIENTE. Antecedentes: D-087 y D-088.
Se congela (commit + SHA-256 del protocolo y de `configs/experimental_post_informe/e0_e2_v1.json`) **antes** de la primera corrida; cualquier cambio posterior es una enmienda fechada.

## 1. Alcance y presupuesto
DenseNet121-A, 3 configuraciones × 5 folds × 3 semillas (42, 43, 44) = **45 corridas** + **1 humo** = **46 intentos planificados** registrados en `results/experimental_post_informe/e0_e2_v1/libro_mayor.jsonl` (append-only; 46 eventos `planificada`; un evento `iniciada` por intento). El ejecutor rechaza el intento 47 y **no reintenta automáticamente**: un fallo técnico consume su intento; reponerlo exige decisión y entrada de la autora. Fases autorizadas por separado: humo → E0 → E1 → E2.

## 2. Validación interna (selección separada de la evaluación)
Fold externo k (evaluado una sola vez, al final); fold interno j(k) = (k+1) mod 5 (validación: parada y checkpoint); entrenamiento = los otros 3 folds. Mismos grupos (`group_id`), folds y semillas en E0/E1/E2. El fold k no se carga hasta terminar el entrenamiento y no interviene en parada, checkpoint ni hiperparámetros (se verifica con una prueba).

| k | j | imágenes de entrenamiento (G2→nuevo) | positivas de entrenamiento | positivas de validación interna |
|---|---|---|---|---|
| 0 | 1 | 656→492 | 30→22 | 8 |
| 1 | 2 | 656→492 | 30→22 | 8 |
| 2 | 3 | 656→492 | 30→23 | 7 |
| 3 | 4 | 656→492 | 31→24 | 7 |
| 4 | 0 | 656→492 | 31→23 | 8 |
(positivas por fold 8/8/8/7/7, verificadas en `por_fold.csv` de N2; folds de 164 imágenes [D: configuración G2]). **−25 % de imágenes y de positivas.** El AP absoluto de E0 no es comparable con G2 ni con D-060 (menos datos y selección menos optimista, efectos no separables).

## 3. Receta común (idéntica en E0, E1 y E2)
DenseNet121 preentrenada (referencia `configs/r4_v2/referencia_pesos_preentrenados_v1.json`), cabeza lineal de 2 clases, todo el modelo descongelado; AdamW, **LR pico 1e-4**, weight decay 1e-4; lote 32; AMP; aumento `standard` de G2 (solo entrenamiento); entrada 224 con `ResizeWithPadding`; **16 pasos del optimizador por época**; **máximo 20 épocas (320 pasos)**; semilla de entrenamiento = semilla de la corrida (inicialización de la cabeza idéntica entre configuraciones).
**Selección (regla exacta):** al final de cada época se calcula la entropía cruzada **sin ponderar** sobre las 164 imágenes del fold interno (FP32, modo evaluación). Checkpoint = **mínimo estricto** de esa pérdida (un empate conserva la época más temprana; sin `min_delta`). Parada: si la pérdida no mejora la referencia en más de `min_delta` = 0.001 durante **5** épocas consecutivas (referencia = última mejora por encima de `min_delta`), se detiene. Tras terminar, se recarga el checkpoint en FP32 y se predice **una sola vez** el fold externo (probabilidad de lesión maligna, float32 exacto). Se guardan las probabilidades por época del **fold interno** (no del externo).
**Justificación del tope (trayectorias reales de G2, DenseNet121 [V en `por_corrida.csv`]):** época elegida mediana 9 (5–16), mediana de épocas entrenadas 14; G2 usaba 21 pasos por época y aquí 16, así que 15 épocas de G2 (315 pasos) equivalen a 20 épocas nuevas (320 pasos), que cubren 14/15 selecciones (la restante eligió la época 16 = 336 pasos). Un tope de 15 épocas (240 pasos) habría truncado ≈4/15 selecciones medidas en pasos; por eso se propone 20. Coste: ≤ 20 × 492 imágenes por corrida.

## 4. Configuraciones exactas
- **E0:** pesos de clase CE `total/(2·n_c)` con el conjunto de entrenamiento (≈ 0.52 / 10.2–11.2); lotes aleatorios (`shuffle`), último lote parcial de 12 imágenes (como G2); LR constante 1e-4.
- **E1:** igual que E0 **salvo** el LR. Pasos globales **s = 1…320** (1-based). LR de s: si s ≤ 16, `1e-4·s/16` (**primer LR = 6.25e-6** en s = 1; 1e-4 en s = 16); si s > 16, `q=(s−17)/303`, `lr = 1e-6 + (1e-4−1e-6)·0.5·(1+cos(π·q))` (s = 17 → 1e-4 exacto; s = 320 → **1e-6**, mínimo). Orden: antes de cada `optimizer.step()` del paso s se fija el LR de s en todos los grupos (el LR del paso 1 se aplica en su propio paso); el calendario avanza **por paso**, no por época. Es continuo (sin saltos > 6.25e-6), estrictamente creciente en el calentamiento y no creciente después. **Interacción con la parada:** la regla de §3 es idéntica; la parada solo trunca la trayectoria (no se reescala el calendario); si para antes del paso 320 el LR no llega a su mínimo (se registra `lr_final` y época de parada de cada corrida), y el LR menor puede cambiar cuándo deja de mejorar la pérdida interna. Mismo orden de datos y aumentos que E0 para cada semilla (verificado con una prueba). **E1 evalúa conjuntamente calentamiento y coseno; no se pueden atribuir sus efectos por separado.**
- **E2:** receta de E0 con el muestreador de §5 y pesos CE w₀ = 4/7 ≈ 0.5714, w₁ = 4 (razón 7). Se presenta como **estrategia conjunta de muestreo y reponderación** que conserva aproximadamente el balance nominal entre clases; no se afirma que aísle la varianza del gradiente.
- **EMA (reserva, fuera del presupuesto):** no se activa; su condición (promedio entre épocas ≥ +0.02 AP en DenseNet121) no se cumple (D-088: −0.0029).

## 5. Muestreador balanceado (E2)
- **Lote:** exactamente 4 positivas + 28 negativas; **16 lotes por época** (= pasos de E0/E1) → 512 imágenes servidas por época frente a 492 (+4 %); sin lote parcial.
- **Negativas:** en cada época, una permutación nueva del conjunto de negativas de entrenamiento (n₀ = 468–470) **sin reemplazo**; se consumen 448 por época → **≈ 95.3–95.7 % de cobertura por época**; las ≈ 20–22 omitidas cambian cada época (cobertura acumulada completa).
- **Positivas:** flujo de 64 posiciones por época formado por permutaciones **completas** consecutivas de las n₁ = 22–24 positivas (sin reemplazo dentro de cada ciclo); cada positiva aparece **2 o 3 veces por época** (media 64/n₁ = **2.67–2.91**) frente a 1 vez en E0 (≈ 3× más exposiciones: riesgo de memorización de positivas, que debe leerse junto con los resultados). Al cruzar el borde entre ciclos se reordena el inicio del ciclo nuevo para que ninguna positiva se repita dentro de un mismo lote (verificado en 100 épocas por prueba).
- **Aumentación:** cada aparición es un acceso independiente al conjunto de datos, con transformaciones aleatorias independientes.
- **Reproducibilidad:** generador `numpy` con `SeedSequence([semilla, época])` (independiente del RNG de las aumentaciones); en cada ciclo de positivas se reordena el borde para evitar duplicados dentro del lote; `set_seed(semilla)` antes de crear el modelo; los `DataLoader` usan `batch_sampler` y el mismo `worker_init_fn` de G2; se registra el SHA-256 de la secuencia de índices de cada época.
- **Peso efectivo [C]:** razón de sobre-representación de positivas r = n₀/(7·n₁) = 2.79–3.05; razón residual w₁/w₀ = 7. Con la normalización por suma de pesos de la CE de PyTorch, la masa de pérdida positiva es exactamente 0.50 en cada lote de E2; en E0 su esperanza es ≈ 0.41–0.42 y vale 0 en el 20–23 % de los lotes (sin positivas). E2 **no** conserva exactamente el peso efectivo de E0.
- **Presupuesto de actualizaciones:** 16 pasos por época y ≤ 320 pasos en las tres configuraciones.

## 6. Análisis y criterios de éxito (preespecificados)
Unidad bootstrap `group_id`, remuestreos estratificados B = 10 000, semilla 20261121, **mismos índices para E0, E1 y E2**, y sensibilidad no estratificada.
- **Contraste principal (uno por configuración):** ΔAP del **ensamble OOF de 3 semillas** (promedio de probabilidades por imagen entre semillas) frente a E0, con remuestreos pareados por grupo. Contrastes: E1 − E0 y E2 − E0; **IC ajustado por 2 contrastes (Bonferroni, 97.5 %)**; E1 vs E2 solo descriptivo (sin veredicto).
- **Definiciones exactas (implementadas en `analisis_e.py`):** *consistencia por fold* = nº de folds externos (de 5) con ΔAP del ensamble > 0 (AP por fold con n⁺ = 7–8; alta incertidumbre); *consistencia por semilla* = nº de semillas (de 3) con ΔAP del AP OOF de esa semilla > 0; *especificidades nominales* = 0.90 y 0.95 del ensamble (umbral calculado con `src.r4_v2.metricas`, la misma función que N2; no se calcula 0.99); *tolerancia de sensibilidad* = TP(x) − TP(E0) ≥ −2 positivas (de 38) a cada especificidad (TP = sensibilidad × 38, redondeada); *costo* = suma de segundos de época (entrenamiento + validación interna, con sincronización CUDA) de las 15 corridas de la configuración, **sin** carga del modelo, escritura del checkpoint ni predicción externa; costo relativo = segundos(x)/segundos(E0); se informan además épocas, pasos y memoria máxima de GPU.
- **Condiciones.** C1 ΔAP > 0. C2 límite inferior del IC 97.5 % estratificado > 0. C3 ídem no estratificado. C4 ΔAP > 0 en ≥ 4/5 folds. C5 ΔAP > 0 en ≥ 2/3 semillas. C6 ΔROC-AUC ≥ −0.02. C7 y C8 tolerancia de sensibilidad a 0.90 y 0.95. C9 costo relativo ≤ 1.5. C10 las 15 corridas completas de x y de E0.
- **Se informan por separado** (a) **evidencia predictiva** — *mejora exploratoria respaldada* si se cumplen C1–C8 y C10; *mejora descriptiva* si ΔAP ≥ +0.03, C4, C5 y C10 sin cumplir lo anterior; *evidencia exploratoria de empeoramiento* si el límite superior del IC 97.5 % es < 0 en ambos bootstraps; *ausencia de evidencia suficiente* en lo demás— y (b) **elegibilidad final** (= evidencia respaldada **y** C9). Si una mejora positiva no alcanza la adopción, el informe lista sus **condiciones incumplidas**.
- Un IC que incluye 0 **no** se interpreta como equivalencia. El semiancho observado de cada IC se informa como referencia descriptiva; **no se hace un análisis formal de potencia**, de modo que no se afirma que sea imposible detectar mejoras pequeñas, solo que con este diseño el IC esperado es amplio (N2: ±≈0.09). Sin comparación con la literatura (tarea, partición y métricas distintas): no se afirma superioridad frente al estado del arte. Los umbrales 0.03, −0.02, 2 positivas y 1.5× son propuestas fijadas antes de ejecutar.
- No se elige entre E1 y E2 mirando métricas; no se descartan semillas ni corridas; los resultados se interpretan solo después de ejecutar.

## 7. Presupuesto computacional [medición en Falcon pendiente]
Proxy con épocas reales de G2 (DenseNet121; 15 corridas = 223 épocas × 656 imágenes = 146 288 pasadas): E0 con 492 imágenes y parada por paciencia ≈ 0.7–0.9× ese costo; **fase completa ≈ 2.1–2.7×**, cota superior 3.0× (20 épocas × 492 × 45 corridas = 442 800 pasadas). Los segundos reales y la memoria se obtendrán con el humo y con el comando de §9.1; no se anticipan cifras en tiempo.

## 8. Implementación y pruebas
Módulo `src/experimental_post_informe/entrenamiento/` (`particion_interna`, `muestreador`, `receta`, `libro_mayor`, `integridad`, `entrenador`, `analisis_e`, `ejecutar_e`); no modifica R2–R9 ni `src/classification`. Pruebas: `tests/experimental_post_informe/test_entrenamiento.py` (sin torch) y `test_entrenamiento_torch.py` (CPU, imágenes sintéticas de 72 px). Estado: 42 pruebas aprobadas localmente (CPU, torch 2.15); **no** se han ejecutado con CUDA, AMP ni datos reales.

## 9. Comandos
Ver el mensaje de entrega (publicación en Windows, verificación y humo en Falcon, 45 corridas). Todo modo que entrena exige `--autorizacion CONFIRMADO:D-NNN`, la declaración `congelamiento_e0_e2_v1.json` versionada y verificada (SHA-256 + árbol Git limpio) y el libro mayor creado con `--modo planificar`.

## 10. Procedimiento de detención ante fallos
1. Cualquier excepción detiene la fase en el primer fallo; el intento queda `fallida` en el libro mayor y **consume su intento** (sin reintento automático).
2. No se continúa con la configuración siguiente ni se repone el intento sin una entrada de trazabilidad y decisión de la autora; no se amplía el presupuesto de 46.
3. Una ejecución interrumpida (corte de sesión) deja un intento `iniciada`: el ejecutor se niega a continuar hasta `--modo cerrar-interrumpida --id <ID>` (se registra como fallido).
4. Los resultados parciales de un intento fallido no se usan ni se borran; su directorio se conserva.
5. El análisis (`--modo analizar`) solo corre con los 45 intentos completos; con menos, no se informa un contraste.
6. Si el humo falla o muestra un problema de diseño (p. ej., pasos por época ≠ 16, memoria, tiempo extremo), no se inician las 45 corridas y se consulta a la autora.
7. Cualquier resultado que contradiga una guarda (fold externo, test, particiones) detiene el trabajo y se registra.
