from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.agents import create_agent
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
from langchain_core.runnables.graph import MermaidDrawMethod

# 1- Carrega API Key
load_dotenv()
chat = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key = os.getenv("ROUTER_API"),
    model="gpt-oss-120b:free", 
    temperature=0.7
)

# 2 - Define o prompt do sistema
system_message = SystemMessage(content = """
Você é um assistente. Se o usuário pedir contas, use
a ferramenta 'somar'. Caso contrário, apenas responda normalmente
"""
)

# 4 - Definindo a ferramenta de soma
@tool("somar")
def somar(valores: str) -> str:
    """Soma dois números separados por vírgula"""
    try:
        a, b = map(float, valores.split(","))
        return str(a + b)
    except Exception as e:
        return f"Erro ao somar: {str(e)}"

# 5 - Criação do Agente com LangGraph
tools = [somar]
graph = create_agent(
    model=chat,
    tools=tools,
)

export_graph = graph

# 6 - Extrair a resposta final
def extrair_resposta_final(result):
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage) and m.content]
    if ai_messages:
        return ai_messages[-1].content
    else:
        return "Nenhuma resposta final encontrada"
    
# 7 - Testando o Agente
if __name__ == "__main__":
    entrada1 = HumanMessage(content="Quanto é 8 + 5?")
    result1 = export_graph.invoke({"messages":[system_message, entrada1]})

    for m in result1["messages"]:
        print(m)
    resposta_texto_1 = extrair_resposta_final(result1)
    print("Resposta 1: ", resposta_texto_1)
    print()
    
    entrada2 = HumanMessage(content="Quem pintou a Monalisa?")
    result2 = export_graph.invoke({"messages":[system_message, entrada2]})
    for m in result2["messages"]:
        print(m)
    resposta_texto_2 = extrair_resposta_final(result2)
    print("Resposta 2: ", resposta_texto_2)

    # 8 - Gerando a Imagem PNG do Grafo
    png_bytes = export_graph.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.API
    )
    with open("grafo_exemplo2.png", "wb") as f:
        f.write(png_bytes)