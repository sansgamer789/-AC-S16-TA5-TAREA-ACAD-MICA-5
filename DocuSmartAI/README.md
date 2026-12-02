# DocuSmart AI — demo web funcional

Aplicación web con dashboard, carga de PDF, extracción de texto, resúmenes con Gemini, chat basado en PDF e historial SQLite.

## Instalación (Windows / PowerShell)

1. Instala Python 3.11 o 3.12.
2. Abre PowerShell en esta carpeta.
3. Ejecuta:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

4. Abre `.env` y reemplaza `coloca_tu_clave_aqui` con tu clave obtenida desde https://aistudio.google.com/apikey . También puedes introducir la clave en Configuración dentro de la web.
5. Ejecuta:

```powershell
streamlit run app.py
```

6. Abre http://localhost:8501

## Demostración recomendada

- Dashboard vacío → subir PDF con texto seleccionable → ver métricas.
- Resumir → generar resumen → descargar .txt.
- Chat con PDF → preguntar algo que esté en el documento → ver respuesta.
- Historial → comprobar documento, resumen y preguntas guardadas.

## Consideraciones

- No procesa documentos escaneados sin texto seleccionable (no tiene OCR).
- Máximo 15 MB y 250 páginas; el resumen con IA está limitado a 18 fragmentos.
- Las respuestas del chat usan una selección de fragmentos por coincidencia de palabras: pueden omitir información relevante. Las referencias a páginas son generadas por IA y deben verificarse.
- La aplicación requiere Internet y una clave Gemini válida para IA. Los límites, disponibilidad y posibles cargos dependen de Google.
- Es una demo local de un solo usuario, no un servicio público multiusuario con autenticación. No cargues documentos sensibles en una demo pública.
