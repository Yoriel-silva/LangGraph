from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# 1- Carrega API Key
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
    
# 3 - Função de resposta
def responder(state):
    input_message = state.input
    response = chat.invoke([HumanMessage(content=input_message)])
    return GraphState(input=state.input, 
                      output=response.content
                     )
# 4 - Criando o Graph
graph = StateGraph(GraphState)
graph.add_node("responder", responder)
graph.set_entry_point("responder")
graph.set_finish_point("responder")

# 5 - Compilando o Grafo
export_graph = graph.compile()

# 6 - Testando o Agente
if __name__ == "__main__":
    result = export_graph.invoke(GraphState(input="Quem descobriu a América", output=""))
    print(result)
    
    # Visualizar o grafo
    print(export_graph.get_graph().draw_mermaid())