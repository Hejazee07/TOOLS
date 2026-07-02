from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from rich import print


# -------------------------------
# Create Tool
# -------------------------------
@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text."""
    return len(text)


# Dictionary of available tools
# tools = {
#     "get_text_length": get_text_length
# }


# -------------------------------
# Initialize LLM
# -------------------------------
llm = ChatMistralAI(model="mistral-small-2506")

# Bind tools to LLM
llm_with_tool = llm.bind_tools([get_text_length])


# -------------------------------
# User Query
# -------------------------------
# messages = [
#     HumanMessage(
#         content="Return the number of characters in the following text: 'Hello! How are you?'"
#     )
# ]


# -------------------------------
# First LLM Call
# -------------------------------
response = llm_with_tool.invoke(
    "use the get_text_length tool inorder to get the length of text : 'Hello! how are you?'"
)

# print("\nAI Response (Tool Call):")
# print(response)

# messages.append(response)


# -------------------------------
# Execute Tool
# -------------------------------

if response.tool_calls:

    tool_call = response.tool_calls[0]
    tool_result = get_text_length.invoke(tool_call["args"])

    
    final_response = llm_with_tool.invoke(f"The length of text is {tool_result}")




    print("\nFinal Response:")
    print(final_response.content)