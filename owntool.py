# from dotenv import load_dotenv
# load_dotenv()
# from langchain.tools import tool
# from langchain_mistralai import ChatMistralAI
# from langchain_core.messages import HumanMessage

# from rich import print
# #create a tool

# @tool
# def get_text_length(text:str) -> int:
#     """ Returns the number of characters in a given text."""
#     return len(text)

# llm=ChatMistralAI(model="mistral-small-2506")

# #tool binding
# llm_with_tool=llm.bind_tools([get_text_length])

# # result=llm.invoke("Returns the number of characters in a given text: 'Hello! How are you?'")
# # result2=llm_with_tool.invoke("Returns the number of characters in a given text: 'Hello! How are you?'")
# # print(result)
# # print(result2)
# query=HumanMessage("Returns the number of characters in a given text: 'Hello! How are you?'")
# message=[]
# # message.append(query)
# # print(message)
# result=llm_with_tool.invoke(message)
# #print(result)
# if result.tools_calls:
#     tool_name=result.tool_calls[0]["name"]
#     tool_message=tool[tool_name].invoke(result.tool_calls[0])
#     message.append(tool_message)
# result=llm_with_tool.invoke(message)
# print(result)
from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, ToolMessage
from rich import print


# -------------------------------
# Create Tool
# -------------------------------
@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text."""
    return len(text)


# Dictionary of available tools
tools = {
    "get_text_length": get_text_length
}


# -------------------------------
# Initialize LLM
# -------------------------------
llm = ChatMistralAI(model="mistral-small-2506")

# Bind tools to LLM
llm_with_tool = llm.bind_tools([get_text_length])


# -------------------------------
# User Query
# -------------------------------
messages = [
    HumanMessage(
        content="Return the number of characters in the following text: 'Hello! How are you?'"
    )
]


# -------------------------------
# First LLM Call
# -------------------------------
response = llm_with_tool.invoke(messages)

print("\nAI Response (Tool Call):")
print(response)

messages.append(response)


# -------------------------------
# Execute Tool
# -------------------------------
if response.tool_calls:

    tool_call = response.tool_calls[0]

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    print("\nTool Name:", tool_name)
    print("Tool Args:", tool_args)

    tool_result = tools[tool_name].invoke(tool_args)

    print("\nTool Output:", tool_result)

    messages.append(
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tool_call["id"],
        )
    )


# -------------------------------
# Final LLM Call
# -------------------------------
final_response = llm_with_tool.invoke(messages)

print("\nFinal Response:")
print(final_response.content)