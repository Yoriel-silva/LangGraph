from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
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

# 2 - Define o estado do graph
class GraphState(BaseModel):
    input: str
    output: str
    tipo: str = None 
    
# 4 - Função de Realizar Cálculo
def realizar_calculo(state: GraphState) -> GraphState:
    return GraphState(input=state.input, 
                      output="Resposta de cálculo fictício: 42")
    
# 5 - Função para responder perguntas normais
def responder_curiosidade(state: GraphState) -> GraphState:
    response = chat.invoke([HumanMessage(content=state.input)])
    return GraphState(input=state.input,
                      output=response.content)
    
# 6 - Função para tratar perguntas não reconhecidas
def responder_erro(state: GraphState) -> GraphState:
    return GraphState(input=state.input,
                      output="Desculpe, não entendi sua pergunta.")
    
# 7 - Função de classificação dos nodes
def classificar(state: GraphState) -> GraphState:
    pergunta = state.input.lower()
    if any(palavra in pergunta for palavra in ["soma", "quanto é", "+", "calcular"]):
        tipo = "calculo"
    elif any(palavra in pergunta for palavra in ["quem", "onde", "quando", "por que", "qual"]):
        tipo = "curiosidade"
    else:
        tipo = "desconhecido"
    return GraphState(input=state.input,
                      output="",
                      tipo=tipo)
    
# 8 - Criando o Graph e Adicionando os Nodes
graph = StateGraph(GraphState)
graph.add_node("classificar", classificar)
graph.add_node("realizar_calculo", realizar_calculo)
graph.add_node("responder_curiosidade", responder_curiosidade)
graph.add_node("responder_erro", responder_erro)

# 9 - Adicionando condicionais
graph.add_conditional_edges(
    "classificar",
    lambda state: {
        "calculo": "realizar_calculo",
        "curiosidade": "responder_curiosidade",
        "desconhecido": "responder_erro"
    }[state.tipo]
)

# 10 - Definindo entrada e saída e compilação
graph.set_entry_point("classificar")
graph.set_finish_point(["realizar_calculo", "responder_curiosidade", "responder_erro"])
export_graph = graph.compile()

# 11 - Testando o Projeto
if __name__ == "__main__":
    exemplos = [
        "Quanto é 10 + 5?",
        "Quem inventou a lâmpada?",
        "Me diga um comando especial"
    ]
    for exemplo in exemplos:
        result = export_graph.invoke(GraphState(input=exemplo, output=""))
        print(f"Pergunta: {exemplo}\nResposta: {result['output']}\n")

    # 12 - Gerando a Imagem PNG do Grafo
    png_bytes = export_graph.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.API
    )
    with open("grafo_exemplo3.png", "wb") as f:
        f.write(png_bytes)
    
    print(export_graph.get_graph().draw_mermaid())