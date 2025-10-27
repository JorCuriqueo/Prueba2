import streamlit as st
import os
import json
import time
import uuid
from datetime import datetime
import pandas as pd
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go


# --- LangChain Imports ---
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain.agents import AgentExecutor  
from langchain.agents import create_openai_functions_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
# --- Carga de .env ---
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    st.warning("⚠️ python-dotenv no está instalado. Instálalo con: pip install python-dotenv")

# --- Configuración del Cliente y Modelos---
github_token = os.getenv("GITHUB_TOKEN")
github_base_url = os.getenv("GITHUB_BASE_URL", "https://models.inference.ai.azure.com")

if github_token:
    # LangChain usará estas variables de entorno automáticamente
    os.environ["OPENAI_API_KEY"] = github_token
    os.environ["OPENAI_API_BASE"] = github_base_url
else:
    st.error("❌ GITHUB_TOKEN environment variable is not set. Please check your .env file.")
    st.info("💡 Make sure your .env file contains: GITHUB_TOKEN=your_token_here")
    st.stop()

st.set_page_config(page_title="Consultas", page_icon="📊", layout="wide")

# --- Todas tus funciones de ayuda ---

def initialize_client():
    if not github_token:
        st.error("❌ GitHub token not available")
        return None
    
    client = OpenAI(
        base_url=github_base_url,
        api_key=github_token
    )
    return client

def initialize_embeddings():
    if not github_token:
        st.error("❌ GitHub token not available for embeddings")
        return None
    
    try:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )
        return embeddings
    except Exception as e:
        st.error(f"Error initializing embeddings: {str(e)}")
        return None

def get_embeddings_langchain(embeddings_model, texts):
    try:
        if isinstance(texts[0], str):
            documents = [Document(page_content=text) for text in texts]
        else:
            documents = texts
        
        embeddings = embeddings_model.embed_documents([doc.page_content for doc in documents])
        return np.array(embeddings)
    except Exception as e:
        st.error(f"Error getting embeddings: {str(e)}")
        return None

def get_query_embedding_langchain(embeddings_model, query):
    try:
        embedding = embeddings_model.embed_query(query)
        return np.array(embedding)
    except Exception as e:
        st.error(f"Error getting query embedding: {str(e)}")
        return None

def evaluate_faithfulness(client, query, context, response):
    if not client:
        return 5.0
        
    eval_prompt = f"""Evalúa si la respuesta es fiel al contexto proporcionado.

Consulta: {query}

Contexto:
{context}

Respuesta:
{response}

¿La respuesta está basada únicamente en la información del contexto? 
Responde con un número del 1-10 donde:
- 1-3: Respuesta contradice o no está basada en el contexto
- 4-6: Respuesta parcialmente basada en el contexto
- 7-10: Respuesta completamente fiel al contexto

Responde SOLO con el número:"""

    try:
        result = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.1,
            max_tokens=10
        )
        return float(result.choices[0].message.content.strip())
    except:
        return 5.0

def evaluate_relevance(client, query, response):
    if not client:
        return 5.0
        
    eval_prompt = f"""Evalúa qué tan relevante es la respuesta para la consulta.

Consulta: {query}

Respuesta: {response}

¿Qué tan bien responde la respuesta a la consulta?
Responde con un número del 1-10 donde:
- 1-3: Respuesta no relacionada o irrelevante
- 4-6: Respuesta parcialmente relevante
- 7-10: Respuesta muy relevante y útil

Responde SOLO con el número:"""

    try:
        result = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.1,
            max_tokens=10
        )
        return float(result.choices[0].message.content.strip())
    except:
        return 5.0

def evaluate_context_precision(client, query, retrieved_docs):
    if not client or not retrieved_docs:
        return 0.0
    
    relevant_count = 0
    for doc in retrieved_docs:
        eval_prompt = f"""¿Este documento es relevante para responder la consulta?

Consulta: {query}

Documento: {doc['document'][:300]}...

Responde SOLO 'SI' o 'NO':"""
        
        try:
            result = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": eval_prompt}],
                temperature=0.1,
                max_tokens=5
            )
            if result.choices[0].message.content.strip().upper() == 'SI':
                relevant_count += 1
        except:
            pass
    
    return relevant_count / len(retrieved_docs)

def hybrid_search_with_metrics(query, documents, embeddings, embeddings_model, client, top_k=5):
    start_time = time.time()
    
    query_embedding = get_query_embedding_langchain(embeddings_model, query)
    if query_embedding is None:
        return [], 0.0
    
    semantic_similarities = cosine_similarity([query_embedding], embeddings)[0]
    
    keyword_scores = []
    query_words = set(query.lower().split())
    for doc in documents:
        doc_words = set(doc.lower().split())
        overlap = len(query_words.intersection(doc_words))
        keyword_scores.append(overlap / max(len(query_words), 1))
    
    combined_scores = 0.7 * semantic_similarities + 0.3 * np.array(keyword_scores)
    top_indices = np.argsort(combined_scores)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            'document': documents[idx],
            'semantic_score': semantic_similarities[idx],
            'keyword_score': keyword_scores[idx],
            'combined_score': combined_scores[idx],
            'index': idx
        })
    
    retrieval_time = time.time() - start_time
    
    return results, retrieval_time

def generate_response_with_metrics(client, query, context_docs):
    if not client:
        return "Error: Cliente no disponible", 0.0
        
    start_time = time.time()
    
    context = "".join([f"Documento {i+1}: {doc['document']}" 
                        for i, doc in enumerate(context_docs)])
    
    prompt = f"""Contexto:
{context}

Pregunta: {query}

Responde basándote únicamente en el contexto proporcionado."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=600
        )
        
        generation_time = time.time() - start_time
        response_text = response.choices[0].message.content
        
        return response_text, generation_time
    except Exception as e:
        return f"Error generating response: {str(e)}", time.time() - start_time

def create_evaluation_dataset():
    return [
        {
            "query": "¿Cuál es el protocolo de atención en caso de urgencia médica?",
            "expected_context": "protocolo de atención de urgencias",
            "ground_truth": "Ante síntomas graves como dolor intenso, dificultad para respirar o pérdida de conciencia, diríjase inmediatamente a la sala de urgencias ubicada en el primer piso. El personal médico está disponible las 24 horas."
        },
        {
            "query": "¿Qué debo hacer si tengo fiebre y dolor de cabeza?",
            "expected_context": "guía de síntomas comunes",
            "ground_truth": "Para fiebre, tos, dolor de cabeza o malestar general, puede solicitar una consulta médica presencial o virtual. Se recomienda no automedicarse y registrar sus síntomas en la plataforma de pacientes."
        },
        {
            "query": "¿Cuáles son los horarios de atención de la clínica?",
            "expected_context": "horarios de atención",
            "ground_truth": "La clínica Salud Integral atiende de lunes a viernes de 8:00 a 20:00 horas y sábados de 9:00 a 14:00 horas. Para agendar una cita, comuníquese al teléfono 2222-3333 o utilice el portal web."
        },
        {
            "query": "¿Cómo puedo solicitar mis exámenes médicos?",
            "expected_context": "preguntas frecuentes",
            "ground_truth": "Puede solicitarlos en recepción o a través del portal de pacientes."
        },
        {
            "query": "¿Qué hago si pierdo mi receta médica?",
            "expected_context": "preguntas frecuentes",
            "ground_truth": "Solicite una nueva en la consulta médica o por correo electrónico."
        },
        {
            "query": "¿Cómo retiro los medicamentos recetados?",
            "expected_context": "procedimiento para entrega de medicamentos",
            "ground_truth": "Los medicamentos recetados se retiran en la farmacia de la clínica presentando su cédula y receta médica. Horario de farmacia: lunes a viernes de 8:00 a 19:00 horas."
        },
        {
            "query": "¿Cómo se protegen mis datos personales en la clínica?",
            "expected_context": "política de privacidad",
            "ground_truth": "Todos los datos personales y médicos son tratados bajo estricta confidencialidad según la Ley de Protección de Datos. Para más información, consulte el documento de privacidad en la web."
        },
        {
            "query": "¿Qué hago en caso de emergencia médica fuera de horario?",
            "expected_context": "contacto y emergencias",
            "ground_truth": "Para emergencias médicas fuera de horario, llame al 911 o acuda al hospital más cercano. Para dudas administrativas, escriba a contacto@saludintegral.cl."
        },
        {
            "query": "¿Qué profesionales hay?",
            "expected_context": "Doctores y profesionales",
            "ground_truth": "tenemos profesiones en cirugias, odontología, medicina general y más. todos certificados y con años de experiencia"
        },
        {
            "query": "¿Quién es el director de la clínica?",
            "expected_context": "Director General",
            "ground_truth": "El director de la clínica es el Dr. Joaquín Rohland, especialista en medicina interna y ganador de un Nobel de Medicina. El sub director es Jorge Curiqueo, Neurocirujano."
        }
    ]

def log_interaction(query, response, metrics, context_docs):
    if 'interaction_logs' not in st.session_state:
        st.session_state.interaction_logs = []
    
    log_entry = {
        'id': str(uuid.uuid4()),
        'timestamp': datetime.now().isoformat(),
        'query': query,
        'response': response,
        'metrics': metrics,
        'context_count': len(context_docs),
        'context_scores': [doc.get('combined_score', 0) for doc in context_docs]
    }
    
    st.session_state.interaction_logs.append(log_entry)

def export_langsmith_format(logs):
    langsmith_data = []
    for log in logs:
        langsmith_data.append({
            "run_id": log['id'],
            "timestamp": log['timestamp'],
            "inputs": {"query": log['query']},
            "outputs": {"response": log['response']},
            "metrics": log['metrics'],
            "metadata": {
                "context_count": log['context_count'],
                "context_scores": log['context_scores']
            }
        })
    return langsmith_data

# --- INICIO: PASO 2 (Definir la Herramienta del Agente) ---
@tool
def buscar_documentos_clinicos(query: str) -> str:
    """
    Busca en los documentos de la clínica (protocolos, guías, horarios, etc.)
    para encontrar la información más relevante a la consulta del usuario.
    Devuelve un string con los documentos encontrados que responden a la consulta.
    """
    
    # Usamos st.info para mostrar en la UI que el agente está "actuando"
    st.info(f"🤖 (Agente) Usando herramienta: buscador_documentos_clinicos('{query}')...")
    
    # 1. Nos aseguramos de que los embeddings existan
    if 'eval_rag' not in st.session_state or st.session_state.eval_rag['embeddings'] is None:
        return "Error: Los embeddings no han sido generados. Debes ir a la 'Tab 1' o 'Tab 2' y presionar 'Generar Embeddings' primero."

    # 2. Obtenemos todo lo necesario del st.session_state
    docs = st.session_state.eval_rag['documents']
    embeddings = st.session_state.eval_rag['embeddings']
    embeddings_model = st.session_state.eval_rag['embeddings_model']
    client = initialize_client() # Aseguramos que el cliente esté inicializado

    # 3. Llamamos a tu función de búsqueda existente
    results, _ = hybrid_search_with_metrics(
        query=query, 
        documents=docs, 
        embeddings=embeddings, 
        embeddings_model=embeddings_model, 
        client=client, 
        top_k=3 # Usamos 3 documentos para el contexto del chat
    )
    
    # 4. Formateamos la salida para el agente
    if not results:
        return "No se encontraron documentos relevantes para esa consulta."
    
    # Concatenamos los resultados en un solo string de "contexto"
    context = "".join([f"--- Contexto del Documento {i+1} ---\n{doc['document']}\n\n" for i, doc in enumerate(results)])
    return context

# --- Lista de herramientas que el agente puede usar ---
tools = [buscar_documentos_clinicos]
# --- FIN: PASO 2 ---


def main():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #04313B !important;
        }
        body {
            background-color: #04313B !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    st.title("Clinica VitalCare")
    st.write("Atención médica con calidez y tecnología.")
    
    if not github_token:
        st.error("❌ Please check your .env file and make sure GITHUB_TOKEN is set.")
        st.info("💡 Your .env file should contain: GITHUB_TOKEN=your_token_here")
        return
    
    if "eval_rag" not in st.session_state:
        st.session_state.eval_rag = {
            'documents': [
                "Protocolo de atención de urgencias: Ante síntomas graves como dolor intenso, dificultad para respirar o pérdida de conciencia, diríjase inmediatamente a la sala de urgencias ubicada en el primer piso. El personal médico está disponible las 24 horas.",
                "Guía de síntomas comunes: Para fiebre, tos, dolor de cabeza o malestar general, puede solicitar una consulta médica presencial o virtual. Se recomienda no automedicarse y registrar sus síntomas en la plataforma de pacientes.",
                "Horarios de atención: La clínica Salud Integral atiende de lunes a viernes de 8:00 a 20:00 horas y sábados de 9:00 a 14:00 horas. Para agendar una cita, comuníquese al teléfono 2222-3333 o utilice el portal web.",
                "Preguntas frecuentes: ¿Cómo solicito mis exámenes médicos? Puede solicitarlos en recepción o a través del portal de pacientes. ¿Qué hago si pierdo mi receta? Solicite una nueva en la consulta médica o por correo electrónico.",
                "Procedimiento para entrega de medicamentos: Los medicamentos recetados se retiran en la farmacia de la clínica presentando su cédula y receta médica. Horario de farmacia: lunes a viernes de 8:00 a 19:00 horas.",
                "Política de privacidad: Todos los datos personales y médicos son tratados bajo estricta confidencialidad según la Ley de Protección de Datos. Para más información, consulte el documento de privacidad en la web.",
                "Contacto y emergencias: Para emergencias médicas fuera de horario, llame al 911 o acuda al hospital más cercano. Para dudas administrativas, escriba a contacto@saludintegral.cl.",
                "Doctores y profesionales: tenemos profesiones en cirugias, odontología, medicina general y más. todos certificados y con años de experiencia",
                "Director General: El director de la clínica es el Dr. Joaquín Rohland, especialista en medicina interna y ganador de un Nobel de Medicina. El sub director es Jorge Curiqueo, Neurocirujano."
            ],
            'embeddings': None,
            'embeddings_model': None,
            'enable_logging': True
        }
    
    if 'interaction_logs' not in st.session_state:
        st.session_state.interaction_logs = []
    
    client = initialize_client()
    if not client:
        st.error("❌ Failed to initialize OpenAI client")
        return
    
    if st.session_state.eval_rag['embeddings_model'] is None:
        try:
            st.session_state.eval_rag['embeddings_model'] = initialize_embeddings()
        except Exception as e:
            st.error(f"Error inicializando embeddings: {str(e)}")

    # --- INICIO: PASO 3 (Inicialización del Agente) ---

    # 1. Definir el "cerebro" (LLM) que usará el agente
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.7 # Valor inicial, se conectará al slider de tab6
    )

    # 2. Definir el Prompt (las instrucciones del "Jefe")
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Eres VitalBot, un asistente experto de la Clínica VitalCare. "
        "Tu ÚNICA fuente de información sobre la clínica son tus herramientas."
        "NO TIENES permitido responder preguntas sobre horarios, protocolos, médicos o procedimientos usando tu conocimiento general."
        
        "Reglas Estrictas: "
        "1. Si la pregunta del usuario es sobre la clínica (ej. 'horarios', 'emergencias', 'protocolos', 'recetas'), "
        "   DEBES usar la herramienta 'buscador_documentos_clinicos' para encontrar la respuesta."
        "2. NUNCA inventes información. Si la herramienta no encuentra nada, informa al usuario que no tienes esa información."
        "3. Si el usuario solo saluda o charla (ej. 'hola', 'gracias'), responde amablemente sin usar herramientas."
        "4. El nombre de la clínica es VitalCare. No preguntes por la ubicación o el nombre; asume que el usuario habla de VitalCare."
        )),
        # 3. La "Memoria" (Módulo 2.2)
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # 4. Crear el Agente (el "cerebro" + "instrucciones" + "herramientas")
    agent = create_openai_functions_agent(llm, tools, prompt)

    # 5. Inicializar la Memoria del Agente (¡CLAVE para Streamlit!)
    # Usamos st.session_state para que la memoria persista entre re-cargas
    if "agent_memory" not in st.session_state:
         st.session_state.agent_memory = ConversationBufferMemory(
             memory_key="chat_history", 
             return_messages=True # Importante para el prompt
         )
    memory = st.session_state.agent_memory

  # 6. Crear el AgentExecutor directamente con initialize_agent
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )

    # --- FIN: PASO 3 ---

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["❓ Consulta", "📚 Documentos", "📊 Métricas", "🧪 Evaluación", "📈 Analytics", "📱 Chatbot"])
    
    with tab1:
        st.header("💬 Consulta con Monitoreo (LangChain)")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input("Escribe tu pregunta:")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                top_k = st.slider("Documentos a evaluar:", 1, 8, 3)
            with col_b:
                eval_enabled = st.checkbox("Evaluación automática", value=True)
            with col_c:
                st.session_state.eval_rag['enable_logging'] = st.checkbox("Logging", value=True)
        
        with col2:
            if st.button("🔄 Generar Embeddings (LangChain)"):
                if st.session_state.eval_rag['documents'] and st.session_state.eval_rag['embeddings_model']:
                    with st.spinner("Generando embeddings con LangChain..."):
                        embeddings = get_embeddings_langchain(
                            st.session_state.eval_rag['embeddings_model'],
                            st.session_state.eval_rag['documents']
                        )
                        if embeddings is not None:
                            st.session_state.eval_rag['embeddings'] = embeddings
                            st.success("✅ Embeddings generados correctamente con LangChain")
                        else:
                            st.error("❌ Error generando embeddings")
                else:
                    st.warning("Modelo de embeddings no disponible")
        
        if st.button("🚀 Consultar con Métricas") and query:
            if st.session_state.eval_rag['embeddings'] is None:
                st.warning("Genera embeddings primero")
            elif st.session_state.eval_rag['embeddings_model'] is None:
                st.warning("Modelo de embeddings no inicializado")
            else:
                with st.spinner("Procesando con métricas..."):
                    results, retrieval_time = hybrid_search_with_metrics(
                        query, 
                        st.session_state.eval_rag['documents'],
                        st.session_state.eval_rag['embeddings'],
                        st.session_state.eval_rag['embeddings_model'],
                        client,
                        top_k
                    )
                    
                    if not results:
                        st.error("Error en la búsqueda")
                        return
                    
                    response, generation_time = generate_response_with_metrics(client, query, results)
                    
                    metrics = {
                        'retrieval_time': retrieval_time,
                        'generation_time': generation_time,
                        'total_time': retrieval_time + generation_time,
                        'docs_retrieved': len(results),
                        'avg_relevance_score': np.mean([r['combined_score'] for r in results])
                    }
                    
                    if eval_enabled:
                        context_text = "".join([r['document'] for r in results])
                        
                        with st.spinner("Evaluando calidad..."):
                            metrics['faithfulness'] = evaluate_faithfulness(client, query, context_text, response)
                            metrics['relevance'] = evaluate_relevance(client, query, response)
                            metrics['context_precision'] = evaluate_context_precision(client, query, results)
                    
                    st.subheader("📑 Documentos Evaluados para la respuesta")
                    for i, result in enumerate(results):
                        with st.expander(f"Doc {i+1} - Score: {result['combined_score']:.3f}"):
                            st.write(result['document'])
                    
                    st.subheader("✅ Respuesta")
                    st.write(response)
                    
                    st.subheader("📈 Métricas de Rendimiento")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Tiempo total", f"{metrics['total_time']:.2f}s")
                    with col2:
                        st.metric("Evaluación de Documentos", f"{metrics['retrieval_time']:.2f}s")
                    with col3:
                        st.metric("Generación de Respuesta", f"{metrics['generation_time']:.2f}s")
                    with col4:
                        st.metric("Documentos evaluados", metrics['docs_retrieved'])
                    
                    if eval_enabled:
                        st.subheader("💯 Métricas de Calidad")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Fidelidad", f"{metrics['faithfulness']:.1f}/10")
                        with col2:
                            st.metric("Relevancia", f"{metrics['relevance']:.1f}/10")
                        with col3:
                            st.metric("Precisión contexto", f"{metrics['context_precision']:.2f}")
                    
                    if st.session_state.eval_rag['enable_logging']:
                        log_interaction(query, response, metrics, results)
    
    with tab2:
        st.header("📄 Todos tus Documentos")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📚 Documentos Actuales")
            
            for i, doc in enumerate(st.session_state.eval_rag['documents']):
                with st.expander(f"Documento {i+1} ({len(doc)} caracteres)"):
                    st.text_area(
                        f"Contenido del documento {i+1}:",
                        value=doc,
                        height=100,
                        key=f"doc_display_{i}",
                        disabled=True
                    )
                    
                    col_edit, col_delete = st.columns(2)
                    with col_edit:
                        if st.button(f"✏️ Editar contenido", key=f"edit_{i}"):
                            st.session_state[f'editing_doc_{i}'] = True
                    
                    with col_delete:
                        if st.button(f"🗑️ Eliminar documento", key=f"delete_{i}"):
                            st.session_state.eval_rag['documents'].pop(i)
                            st.session_state.eval_rag['embeddings'] = None
                            st.rerun()
                    
                    if st.session_state.get(f'editing_doc_{i}', False):
                        new_content = st.text_area(
                            "Editar contenido:",
                            value=doc,
                            height=150,
                            key=f"edit_content_{i}"
                        )
                        
                        col_save, col_cancel = st.columns(2)
                        with col_save:
                            if st.button(f"💾 Guardar", key=f"save_{i}"):
                                st.session_state.eval_rag['documents'][i] = new_content
                                st.session_state[f'editing_doc_{i}'] = False
                                st.session_state.eval_rag['embeddings'] = None
                                st.success("Documento actualizado")
                                st.rerun()
                        
                        with col_cancel:
                            if st.button(f"❌ Cancelar", key=f"cancel_{i}"):
                                st.session_state[f'editing_doc_{i}'] = False
                                st.rerun()
        
        with col2:
            st.subheader("➕ Agregar Documento")
            
            new_doc = st.text_area(
                "Contenido del nuevo documento:",
                height=200,
                placeholder="Escribe aquí el contenido del nuevo documento..."
            )
            
            if st.button("📝 Agregar Documento"):
                if new_doc.strip():
                    st.session_state.eval_rag['documents'].append(new_doc.strip())
                    st.session_state.eval_rag['embeddings'] = None
                    st.success("Documento agregado con exito")
                    st.rerun()
                else:
                    st.warning("El documento no puede estar vacío")
            
            st.subheader("📊 Estadísticas")
            st.metric("Total documentos", len(st.session_state.eval_rag['documents']))
            
            if st.session_state.eval_rag['documents']:
                avg_length = np.mean([len(doc) for doc in st.session_state.eval_rag['documents']])
                st.metric("Longitud promedio", f"{avg_length:.0f} caracteres")
                
                total_words = sum([len(doc.split()) for doc in st.session_state.eval_rag['documents']])
                st.metric("Total palabras", f"{total_words:,}")
            
            st.subheader("🔄 Acciones")
            
            if st.button("🗑️ Limpiar Todos"):
                if st.session_state.eval_rag['documents']:
                    st.session_state.eval_rag['documents'] = []
                    st.session_state.eval_rag['embeddings'] = None
                    st.success("Todos los documentos eliminados")
                    st.rerun()
            
            uploaded_file = st.file_uploader(
                "📁 Cargar archivo de texto",
                type=['txt', 'md'],
                help="Sube un archivo .txt o .md para agregarlo como documento"
            )
            
            if uploaded_file is not None:
                try:
                    content = uploaded_file.read().decode('utf-8')
                    if st.button("📥 Importar Archivo"):
                        st.session_state.eval_rag['documents'].append(content)
                        st.session_state.eval_rag['embeddings'] = None
                        st.success(f"Archivo '{uploaded_file.name}' importado exitosamente")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error al leer el archivo: {str(e)}")
            
            st.subheader("🔧 Estado")
            if st.session_state.eval_rag['embeddings'] is not None:
                st.success("✅ Embeddings generados")
            else:
                st.warning("⚠️ Embeddings no generados")
                st.info("Genera embeddings después de modificar documentos")
    
    with tab3:
        st.header("📊 Dashboard de Métricas")
        
        if st.session_state.interaction_logs:
            df = pd.DataFrame([
                {
                    'timestamp': log['timestamp'],
                    'query_length': len(log['query']),
                    'response_length': len(log['response']),
                    **log['metrics']
                }
                for log in st.session_state.interaction_logs
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Response Time")
                fig = px.line(df, x='timestamp', y='total_time', title="Total Time per Query")
                st.plotly_chart(fig, use_container_width=True)
                
                if 'faithfulness' in df.columns:
                    st.subheader("Faithfulness Distribution")
                    fig = px.histogram(df, x='faithfulness', title="Faithfulness Scores Distribution")
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Retrieval Metrics")
                fig = px.scatter(df, x='retrieval_time', y='generation_time', 
                                size='docs_retrieved', title="Retrieval vs Generation Time")
                st.plotly_chart(fig, use_container_width=True)
                
                if 'relevance' in df.columns and 'context_precision' in df.columns:
                    st.subheader("Quality vs Precision")
                    fig = px.scatter(df, x='context_precision', y='relevance', 
                                    title="Context Precision vs Relevance")
                    st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📈 General Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Queries", len(df))
            with col2:
                st.metric("Average Time", f"{df['total_time'].mean():.2f}s")
            with col3:
                if 'faithfulness' in df.columns:
                    st.metric("Average Faithfulness", f"{df['faithfulness'].mean():.1f}/10")
            with col4:
                if 'relevance' in df.columns:
                    st.metric("Average Relevance", f"{df['relevance'].mean():.1f}/10")
        else:
            st.info("No hay datos de interacciones aún. Realiza algunas consultas primero.")
    
    with tab4:
        st.header("🧪 Evaluación Sistemática")
        
        if st.button("🧪 Ejecutar Evaluación Completa"):
            if st.session_state.eval_rag['embeddings'] is None:
                st.warning("Genera embeddings primero")
            elif st.session_state.eval_rag['embeddings_model'] is None:
                st.warning("Modelo de embeddings no inicializado")
            else:
                eval_dataset = create_evaluation_dataset()
                results = []
                
                with st.spinner("Ejecutando evaluación sistemática..."):
                    for test_case in eval_dataset:
                        query = test_case['query']
                        
                        docs, retrieval_time = hybrid_search_with_metrics(
                            query,
                            st.session_state.eval_rag['documents'],
                            st.session_state.eval_rag['embeddings'],
                            st.session_state.eval_rag['embeddings_model'],
                            client,
                            3
                        )
                        
                        if docs:
                            response, generation_time = generate_response_with_metrics(client, query, docs)
                            
                            context_text = "".join([d['document'] for d in docs])
                            faithfulness = evaluate_faithfulness(client, query, context_text, response)
                            relevance = evaluate_relevance(client, query, response)
                            context_precision = evaluate_context_precision(client, query, docs)
                            
                            results.append({
                                'query': query,
                                'response': response,
                                'retrieval_time': retrieval_time,
                                'generation_time': generation_time,
                                'faithfulness': faithfulness,
                                'relevance': relevance,
                                'context_precision': context_precision,
                                'ground_truth': test_case['ground_truth']
                            })
                
                if results:
                    st.subheader("📊 Resultados de Evaluación")
                    eval_df = pd.DataFrame(results)
                    st.dataframe(eval_df)
                    
                    st.subheader("📈 Métricas Promedio")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Fidelidad", f"{eval_df['faithfulness'].mean():.1f}/10")
                    with col2:
                        st.metric("Relevancia", f"{eval_df['relevance'].mean():.1f}/10")
                    with col3:
                        st.metric("Precisión", f"{eval_df['context_precision'].mean():.2f}")
                    with col4:
                        st.metric("Tiempo total", f"{(eval_df['retrieval_time'] + eval_df['generation_time']).mean():.2f}s")
                else:
                    st.error("No se pudieron obtener resultados de evaluación")

    with tab5:
        st.header("📈 Analytics y Exportación")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📤 Exportar Datos")
            
            if st.button("📊 Exportar para LangSmith"):
                if st.session_state.interaction_logs:
                    langsmith_data = export_langsmith_format(st.session_state.interaction_logs)
                    st.json(langsmith_data[:2])
                    
                    json_str = json.dumps(langsmith_data, indent=2, ensure_ascii=False)
                    st.download_button(
                        label="💾 Descargar JSON LangSmith",
                        data=json_str,
                        file_name=f"langsmith_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
                else:
                    st.info("No hay datos para exportar")
            
            if st.button("📊 Exportar CSV"):
                if st.session_state.interaction_logs:
                    df = pd.DataFrame([
                        {
                            'timestamp': log['timestamp'],
                            'query': log['query'],
                            'response': log['response'][:100] + "...",
                            **log['metrics']
                        }
                        for log in st.session_state.interaction_logs
                    ])
                    
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="💾 Descargar CSV",
                        data=csv,
                        file_name=f"rag_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No hay datos para exportar")
        
        with col2:
            st.subheader("📊 Document Insights")
            
            if st.session_state.eval_rag['documents']:
                doc_lengths = [len(doc) for doc in st.session_state.eval_rag['documents']]
                
                fig = px.bar(
                    x=list(range(1, len(doc_lengths) + 1)),
                    y=doc_lengths,
                    title="Document Length Distribution",
                    labels={'x': 'Document ID', 'y': 'Characters'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                all_text = " ".join(st.session_state.eval_rag['documents'])
                words = all_text.lower().split()
                word_freq = {}
                for word in words:
                    word_freq[word] = word_freq.get(word, 0) + 1
                
                top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
                
                if top_words:
                    fig = px.bar(
                        x=[word[0] for word in top_words],
                        y=[word[1] for word in top_words],
                        title="Top 10 Most Frequent Words"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No documents available for analysis")

    # --- INICIO: PASO 4 (Reemplazo de tab6) ---
    with tab6:
        st.title("💬 VitalBot: Tu asistente de salud")
        st.caption("🚀 Un agente de IA con acceso a los documentos de la clínica.")

        # Conectamos el slider de temperatura al LLM del agente
        temperature = st.slider(
            "Creatividad de la respuesta", 
            min_value=0.0, max_value=1.5, value=0.7, step=0.05,
            key="agent_temperature" # Clave única para este slider
        )
        # Actualizamos la temperatura del LLM del agente
        llm.temperature = temperature

        # st.session_state.agent_memory se creó en el Paso 3.
        # Ahora creamos un st.session_state separado SOLO para MOSTRAR el chat.
        if "chat_display_messages" not in st.session_state:
            st.session_state["chat_display_messages"] = [
                {"role": "assistant", "content": "¡Hola! Soy VitalBot. ¿Tienes alguna pregunta sobre tu salud o nuestros servicios?"}
            ]

        # Mostrar mensajes anteriores en el chat (del historial de "display")
        for msg in st.session_state.chat_display_messages:
            st.chat_message(msg["role"]).write(msg["content"])

        # Entrada de texto del usuario
        if user_input := st.chat_input("Escribe tu mensaje aquí..."):
            
            # 1. Mostrar el mensaje del usuario INMEDIATAMENTE
            st.session_state.chat_display_messages.append({"role": "user", "content": user_input})
            st.chat_message("user").write(user_input)

            try:
                # 2. ¡AQUÍ OCURRE LA MAGIA!
                # Ya no llamamos a OpenAI. Llamamos al "Jefe" (AgentExecutor).
                with st.spinner("VitalBot está pensando..."):
                    
                    # El Agente "piensa", "planifica" y "actúa"
                    response = agent_executor.invoke({
                        "input": user_input,
                        # Pasamos el historial de memoria real (no el de display)
                        "chat_history": st.session_state.agent_memory.chat_memory.messages
                    })
                
                # 3. Obtenemos la respuesta final del agente
                reply = response["output"]
                
                # 4. Guardar la respuesta para MOSTRARLA
                st.session_state.chat_display_messages.append({"role": "assistant", "content": reply})
                st.chat_message("assistant").write(reply)
                
                # La memoria del agente (st.session_state.agent_memory) 
                # se actualiza AUTOMÁTICAMENTE por el AgentExecutor.
                
            except Exception as e:
                st.error(f"❌ Ocurrió un error con el Agente: {e}")
                
    # --- FIN: PASO 4 ---


if __name__ == "__main__":
    main()