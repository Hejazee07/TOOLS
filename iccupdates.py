from dotenv import load_dotenv
load_dotenv()
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = TavilySearchResults(max_results=5)

llm = ChatMistralAI(
    model="mistral-small-2506"
)

parser = StrOutputParser()

prompt = ChatPromptTemplate.from_template(
    """ You are a helpful AI Assistant
    Give the latest update about the {data} for ICC mens matches in 2026 (Test, ODI, and T20I formats).
    you can take the data from espncricinfo or cricbuzz
"""
)

chain = prompt | llm | parser

query = "ICC men's cricket scores and updates 2026 Test ODI T20I"
result1 = search_tool.run(query)

result = chain.invoke({"data": result1})

print(result)

print(search_tool.description)
print(search_tool.name)
print(search_tool.args)