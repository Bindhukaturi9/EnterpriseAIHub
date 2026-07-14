import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()

print("API KEY:", os.getenv("GOOGLE_API_KEY")[:10])
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

response = llm.invoke("Say hello in one sentence")

print(response.content)