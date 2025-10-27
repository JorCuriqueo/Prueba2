Requerimientos e Instalación
Repositorio: [Enlace a tu repositorio GitHub]

Variables de Entorno: Se requiere un archivo .env en la raíz del proyecto con las siguientes claves (ver archivo .env.example en el repositorio):

GITHUB_TOKEN: Clave API para el endpoint de inferencia.

GITHUB_BASE_URL: URL del endpoint de inferencia. (Nota: El código mapea GITHUB_TOKEN a OPENAI_API_KEY y GITHUB_BASE_URL a OPENAI_API_BASE internamente para compatibilidad con LangChain).

Instalación:

Clonar el repositorio.

Crear un ambiente virtual: python -m venv venv

Activar el ambiente: source venv/Scripts/activate (o similar)

Instalar dependencias: pip install -r requirements.txt (Asegúrate de crear este archivo con pip freeze > requirements.txt)

Ejecución y Flujo de Uso
Asegurar que el archivo .env esté configurado.

Ejecutar la aplicación: streamlit run prueba/prueba.py

Importante: Ir a la pestaña "Documentos" o "Consulta" y presionar "Generar Embeddings" antes de usar el Chatbot (Agente).

Interactuar con el agente en la pestaña "Chatbot".

Explorar las otras pestañas para gestión de documentos, evaluación y métricas.