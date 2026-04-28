from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
from langchain_core.runnables.graph import MermaidDrawMethod
from dotenv import load_dotenv
import os

# 1 - Carregar variáveis de ambiente
load_dotenv()
chat = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key = os.getenv("ROUTER_API"),
    model="gpt-oss-120b:free", 
    temperature=0.7
)

# 2 - Definição do StateGraph
class GraphState(BaseModel):
    input: str
    output: str
    
# 2 - Função de resposta
def responder(state):
    input_message = state.input
    response = chat.invoke([HumanMessage(content=input_message)])
    return GraphState(input=state.input, 
                      output=response.content
                     )

# 3 - Criando o Graph
graph = StateGraph(GraphState)
graph.add_node("responder", responder)
graph.set_entry_point("responder")
graph.set_finish_point("responder")

# 6 - Compilando o Grafo
export_graph = graph.compile()

# 7 - Gerando a Imagem PNG do Grafo
png_bytes = export_graph.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.API
)
with open("grafo_exemplo1.png", "wb") as f:
    f.write(png_bytes)