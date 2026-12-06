# Entorno tecnológico — BioObserva

Registro del entorno de ejecución de la plataforma de ciencia ciudadana. Las versiones de la columna **Instalada** se midieron el 5 de diciembre de 2026 en esta máquina (Windows 10, Python 3.10.0, MSC v.1929 64 bit).

Hay dos piezas desplegables:

| Pieza | Carpeta | Qué ejecuta | Dirección local |
|---|---|---|---|
| Aplicación Streamlit con motor de IA | `STREAMLIT/` | `streamlit run app.py` | http://localhost:8501 |
| API REST | `backend/` | `uvicorn backend.app.main:app --reload` | http://127.0.0.1:8000 |
| Interfaz Streamlit de la API | `frontend/` | `streamlit run frontend/app.py` | http://localhost:8501 |

La aplicación de `STREAMLIT/` persiste en SQLite y no publica endpoints HTTP. Los endpoints y los esquemas de esta sección pertenecen a la API FastAPI de `backend/`. Su contrato OpenAPI está en http://127.0.0.1:8000/docs, http://127.0.0.1:8000/redoc y http://127.0.0.1:8000/openapi.json.

La API declara `version` **1.0.0** (`title`: BioObserva API). Esa cifra es la versión del contrato, distinta de la versión del paquete FastAPI.

## 1. Versiones de plataforma

| Componente | Versión instalada | Restricción declarada | Entorno |
|---|---|---|---|
| Python | 3.10.0 | 3.10 o superior | Los tres |
| Streamlit (aplicación con IA) | 1.62.0 | `streamlit>=1.40` | Intérprete del sistema, carpeta `STREAMLIT/` |
| Streamlit (interfaz de la API) | 1.65.0 | `streamlit>=1.38` | `frontend/.venv` |
| FastAPI | 0.162.2 | `fastapi>=0.115` | `backend/.venv` |
| Uvicorn | 0.54.0 | `uvicorn[standard]>=0.30` | `backend/.venv` |
| Pydantic | 2.14.3 | `pydantic>=2.9` | `backend/.venv` |
| Starlette | 1.7.0 | Transitiva de FastAPI | `backend/.venv` |

Arranque de la API, desde la raíz `biodiversity-platform` y con `backend/.venv` activo:

```powershell
uvicorn backend.app.main:app --reload
```

CORS admite solo `http://localhost:8501` y `http://127.0.0.1:8501`, con credenciales, cualquier método y cualquier encabezado. El encabezado `Content-Disposition` queda expuesto para las descargas.

## 2. Dependencias

### 2.1 Aplicación Streamlit con motor de IA (`STREAMLIT/requirements.txt`)

Instaladas en `C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe`.

| Paquete | Declarado | Instalado |
|---|---|---|
| streamlit | >=1.40 | 1.62.0 |
| pandas | >=2.0 | 2.2.3 |
| numpy | >=1.26 | 2.0.2 |
| scipy | >=1.11 | 1.15.2 |
| scikit-learn | >=1.4 | 1.6.1 |
| statsmodels | >=0.14 | 0.15.0 |
| xgboost | >=2.0 | 3.2.0 |
| torch | >=2.2 | 2.10.0 |
| torchvision | >=0.17 | 0.25.0 |
| pillow | >=10.0 | 11.1.0 |
| plotly | >=5.24 | 6.9.0 |
| pyarrow | >=14.0 | 25.0.1 |
| requests | >=2.31 | 2.32.3 |
| joblib | >=1.3 | 1.4.2 |
| openpyxl | >=3.1 | 3.1.5 |
| fpdf2 | >=2.8 | 2.8.8 |
| pytest | >=8.0 | 8.4.2 |

Esta aplicación no depende de FastAPI. Consume la API pública de iNaturalist en `https://api.inaturalist.org/v1` (Perú, `place_id` 7513, observaciones de 2023-01-01 a 2024-12-31).

### 2.2 API FastAPI (`backend/requirements.txt`)

Instaladas en `backend/.venv`.

| Paquete | Declarado | Instalado |
|---|---|---|
| fastapi | >=0.115 | 0.162.2 |
| uvicorn[standard] | >=0.30 | 0.54.0 |
| pydantic | >=2.9 | 2.14.3 |
| pandas | >=2.2 | 2.3.3 |
| numpy | Transitiva | 2.2.6 |
| openpyxl | >=3.1 | 3.1.5 |
| python-multipart | >=0.0.12 | 0.0.32 |
| httpx | >=0.27 | 0.28.1 |
| psycopg[binary] | >=3.2 | 3.3.8 |
| reportlab | >=4.2 | 5.1.0 |
| python-docx | >=1.1 | 1.2.0 |
| pytest | >=8.3,<9 | 8.3.5 |
| starlette | Transitiva | 1.7.0 |

Sin `DATABASE_URL`, la API lee y escribe JSON en `data/mock`. Con `DATABASE_URL`, las mismas respuestas salen de PostgreSQL con PostGIS. La geometría (punto WGS 84) no se agrega al JSON.

### 2.3 Interfaz Streamlit de la API (`frontend/requirements.txt`)

Instaladas en `frontend/.venv`.

| Paquete | Declarado | Instalado |
|---|---|---|
| streamlit | >=1.38 | 1.65.0 |
| pandas | >=2.2 | 2.3.3 |
| numpy | Transitiva | 2.2.6 |
| plotly | >=5.24 | 7.1.0 |
| httpx | >=0.27 | 0.28.1 |
| openpyxl | >=3.1 | 3.1.5 |
| kaleido | >=1 | 1.5.0 |

## 3. Autenticación y roles

`POST /api/v1/auth/login` recibe el id de un usuario de demostración y devuelve `access_token`. Las rutas protegidas exigen:

```http
Authorization: Bearer <access_token>
```

| Usuario | Rol | Puede |
|---|---|---|
| USR-001 | Ciudadano observador | Crear observaciones |
| USR-002 | Validador experto | Validar o rechazar |
| USR-003 | Bióloga investigadora | Descargar reportes |
| USR-004 | Administrador | Descargar reportes y leer la bitácora |

Siguen abiertos, sin token: `GET /health`, el tablero, el listado y el detalle de observaciones, el catálogo de especies y el estado del modelo.

El token es `payload.firma`. El payload es JSON `{"sub":"<user_id>"}` en Base64 url-safe, sin relleno `=`. La firma es HMAC-SHA256 en hexadecimal. La clave sale de `BIOOBSERVA_TOKEN_SECRET` o, en la demo, de `bioobserva-demo-secret`.

Cada login, alta y validación agrega una fila a la bitácora.

## 4. Endpoints

Prefijo de negocio: `/api/v1`. Base local: `http://127.0.0.1:8000`.

| Método | Ruta | Auth | Código de éxito | Entrada | Salida |
|---|---|---|---|---|---|
| GET | `/health` | No | 200 | — | `Health` |
| GET | `/api/v1/dashboard` | No | 200 | — | `Dashboard` |
| GET | `/api/v1/observations` | No | 200 | — | `Observation[]` |
| GET | `/api/v1/observations/{observation_id}` | No | 200 | `observation_id` en la ruta | `Observation` |
| POST | `/api/v1/observations` | USR-001 | 201 | `ObservationCreate` en JSON, o el mismo formulario en `multipart/form-data` con `photo` opcional | `Observation` |
| POST | `/api/v1/observations/{observation_id}/validation` | USR-002 | 200 | `ValidationInput` | `ValidationResult` |
| GET | `/api/v1/species` | No | 200 | — | `Species[]` |
| POST | `/api/v1/auth/login` | No | 200 | `LoginInput` | `LoginResult` |
| GET | `/api/v1/users/me` | Cualquier sesión | 200 | Bearer | `UserPublic` |
| GET | `/api/v1/audit-logs` | USR-004 | 200 | Bearer | `AuditEntry[]` |
| GET | `/api/v1/reports/observations.xlsx` | USR-003 o USR-004 | 200 | Bearer | Archivo `.xlsx` |
| GET | `/api/v1/reports/species.xlsx` | USR-003 o USR-004 | 200 | Bearer | Archivo `.xlsx` |
| GET | `/api/v1/reports/summary.pdf` | USR-003 o USR-004 | 200 | Bearer | Archivo `.pdf` |
| GET | `/api/v1/reports/summary.docx` | USR-003 o USR-004 | 200 | Bearer | Archivo `.docx` |
| GET | `/api/v1/ml/status` | No | 200 | — | `ModelStatus` |

Tipos de los reportes:

| Ruta | `Content-Type` | `Content-Disposition` |
|---|---|---|
| `/api/v1/reports/observations.xlsx` | `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet` | `attachment; filename=observaciones.xlsx` |
| `/api/v1/reports/species.xlsx` | el mismo de Excel | `attachment; filename=especies.xlsx` |
| `/api/v1/reports/summary.pdf` | `application/pdf` | `attachment; filename=resumen_operativo.pdf` |
| `/api/v1/reports/summary.docx` | `application/vnd.openxmlformats-officedocument.wordprocessingml.document` | `attachment; filename=resumen_operativo.docx` |

Códigos de error usados por la API:

| Código | Cuándo | Cuerpo |
|---|---|---|
| 401 | Falta el Bearer, la firma no coincide o el usuario ya no existe | `{"detail": "<mensaje>"}` |
| 403 | El rol no puede ejecutar la acción | `{"detail": "El rol «…» no puede realizar esta acción."}` |
| 404 | La observación o la especie no existe | `{"detail": "<mensaje>"}` |
| 422 | El cuerpo no cumple el esquema, o la foto no es válida | `{"detail": "<mensaje>"}` o la lista de errores de Pydantic |

## 5. Esquemas de entrada y salida

Definidos en `backend/app/schemas.py`. Las fechas de observación viajan como `YYYY-MM-DD`. `observed_at` y `occurred_at` de las respuestas ya guardadas viajan como texto.

### Health

Salida de `GET /health`:

```json
{ "status": "ok", "environment": "demo" }
```

### Dashboard

Salida de `GET /api/v1/dashboard`. `validation_rate` es el porcentaje de observaciones con estado `Validada` sobre el total (0 a 100), numérico.

| Campo | Tipo |
|---|---|
| observations | entero |
| species | entero |
| pending | entero |
| validated | entero |
| validation_rate | número |

### Observation

Salida de listado, detalle y alta. El alta deja `status` en `Pendiente`. Los estados persistidos son `Pendiente`, `Validada` y `Rechazada`.

| Campo | Tipo |
|---|---|
| id | texto, por ejemplo `OBS-0002` |
| species_id | texto |
| common_name | texto |
| scientific_name | texto |
| observer | texto |
| observed_at | texto (`YYYY-MM-DD`) |
| region | texto |
| habitat | texto |
| latitude | número |
| longitude | número |
| status | texto |

La ruta de la foto, si se adjuntó, no forma parte de este JSON.

### ObservationCreate

Entrada de `POST /api/v1/observations`.

| Campo | Tipo | Restricción |
|---|---|---|
| species_id | texto | 1 a 20 caracteres; debe existir en el catálogo |
| observed_at | fecha | `YYYY-MM-DD` |
| region | texto | 1 a 120 caracteres |
| habitat | texto | 1 a 120 caracteres |
| latitude | número | −90 a 90 |
| longitude | número | −180 a 180 |
| observer | texto | 1 a 120 caracteres |

Ejemplo JSON:

```json
{
  "species_id": "SP-001",
  "observed_at": "2026-11-07",
  "region": "Cajamarca",
  "habitat": "Bosque montano",
  "latitude": -6.8,
  "longitude": -78.5,
  "observer": "Ana Observadora"
}
```

El mismo cuerpo puede enviarse como `multipart/form-data`. El campo `photo` es opcional. Si viene, el archivo debe ser jpg, jpeg, png, webp o gif, con tipo `image/jpeg`, `image/png`, `image/webp`, `image/gif`, vacío o `application/octet-stream`, no vacío y de hasta 8 MB.

### ValidationInput

Entrada de `POST /api/v1/observations/{observation_id}/validation`.

| Campo | Tipo | Restricción |
|---|---|---|
| decision | texto | `Validada` o `Rechazada` |
| notes | texto | Opcional; máximo 2000 caracteres; vacío por defecto |
| validator | texto | Opcional; máximo 100 caracteres; `validador.api` por defecto |

```json
{
  "decision": "Validada",
  "notes": "Rasgos coherentes con la especie.",
  "validator": "Luis Validador"
}
```

### ValidationResult

```json
{ "message": "Decisión guardada", "observation_id": "OBS-0002" }
```

| Campo | Tipo |
|---|---|
| message | texto |
| observation_id | texto |

### Species

Elemento de `GET /api/v1/species`.

| Campo | Tipo |
|---|---|
| id | texto, por ejemplo `SP-001` |
| common_name | texto |
| scientific_name | texto |
| family | texto |
| kingdom | texto |
| conservation_status | texto |

### LoginInput

```json
{ "user_id": "USR-002" }
```

| Campo | Tipo |
|---|---|
| user_id | texto |

Un id desconocido responde 401 con `{"detail": "Usuario no registrado."}`.

### LoginResult

| Campo | Tipo |
|---|---|
| access_token | texto |
| token_type | texto; valor `bearer` |
| user | `UserPublic` |

### UserPublic

Salida anidada en el login y cuerpo de `GET /api/v1/users/me`.

| Campo | Tipo |
|---|---|
| id | texto |
| name | texto |
| role | texto |

### AuditEntry

Elemento de `GET /api/v1/audit-logs`. `occurred_at` está en UTC.

| Campo | Tipo |
|---|---|
| id | texto |
| actor | texto |
| occurred_at | texto |
| module | texto (`autenticacion`, `observaciones`, `validaciones`) |
| action | texto (`iniciar_sesion`, `crear`, `validar`) |
| entity_id | texto |
| detail | texto |

### ModelStatus

Salida de `GET /api/v1/ml/status`. El único valor admitido es `no_desplegado`. Esta ruta no devuelve exactitud, F1, matrices ni especies sugeridas.

```json
{ "model_status": "no_desplegado" }
```

## 6. Contrato interno de la aplicación Streamlit

`STREAMLIT/` no expone estos datos por HTTP. `core.inference.Engine.assess` los calcula en el proceso de Streamlit y `core.db` los guarda en `data/plataforma.db`.

Entrada de `assess`: una imagen PIL y un formulario con `observed_on` (`YYYY-MM-DD`), `latitude`, `longitude` y, si el ciudadano la indica, `proposed_species`.

Salida:

| Campo | Tipo | Significado |
|---|---|---|
| top | lista de 5 pares (especie, probabilidad) | Ranking del clasificador |
| species | texto | Especie de mayor probabilidad |
| confidence | número 0–1 | Probabilidad de esa especie |
| similarity | número | Similitud con el centroide de la especie ganadora |
| in_catalog | booleano | La foto supera el umbral de fuera de catálogo |
| geo_percentile | número o nulo | Percentil geográfico de la especie evaluada |
| p_research | número 0–1 | Probabilidad de grado de investigación |
| alerts | lista de textos | Alertas de revisión |
| priority | número 0–100 | Prioridad de revisión experta |
| recommendation | texto | `Consistente: validación rápida sugerida`, `Revisión estándar` o `Revisión experta prioritaria` |
| conf_threshold | número | Umbral de confianza del modelo de especies |

La tabla SQLite `observaciones` guarda identificador, fecha de alta, observador, especie propuesta, fecha y coordenadas de la observación, precisión, descripción, ruta de imagen, los campos de IA anteriores y el resultado experto (`estado`, `especie_validada`, `validador`, `validado_en`, `comentario`). El estado inicial es `Pendiente`.
