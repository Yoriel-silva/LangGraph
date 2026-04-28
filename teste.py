from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
import os 
from dotenv import load_dotenv

# 1 - Configuraçoes iniciais
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

load_dotenv()
chat = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key = os.getenv("ROUTER_API"),
    model="gpt-oss-120b:free", 
    temperature=0.7
)

# 2 - Prompt do Sistema
system_message = SystemMessage(content="""
Você é um pesquisador muito sarcástico e irônico.
Use ferramenta 'search' sempre que necessário, especialmente
para perguntas que exigem informaçõesa da web
"""
)

# 3 - Criando a ferramenta search
@tool("search")
def search_web(query: str = "") -> str:
    """
    Busca informações na web baseada na consulta fornecida.
    
    Args:
        query: Termos para buscar dados na web
        
    Returns: 
        As informações encontradas na web ou uma mensagem indicando
        que nenhuma informação foi encontrada.
    """
    tavily_search = TavilySearchResults(max_results=3)
    search_docs = tavily_search.invoke(query)
    return search_docs
    
# 4 - Criação do agente ReAct
tools = [search_web]
graph = create_agent(
    model=chat, 
    tools=tools,
    # prompt=system_message
)

export_graph = graph