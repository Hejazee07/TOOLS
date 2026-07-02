from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

model=ChatMistralAI(
    model="mistral-small-2506"
)

parser=StrOutputParser()

short_prompt=ChatPromptTemplate.from_template(
    "Explain {topic} in simple words and in 2-3 lines."
)

long_prompt=ChatPromptTemplate.from_template(
    "Explain {topic} in detail."
)

topic = "Black Hole."

chain = RunnableParallel({"short" : RunnableLambda(lambda x : x['short']) | short_prompt | model | parser ,
"long" : RunnableLambda(lambda x : x['long']) | long_prompt | model | parser})

result = chain.invoke({"short" : {"topic" : "Black hole"}, "long" : {"topic" : "Time Travel"}})

print(result['short'])
print(result['long'])