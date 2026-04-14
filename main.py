import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types

# 1. Initialize the API Interface
app = FastAPI(title="Custom Python Agent API")

# Ensure the API key is loaded from the environment
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is missing!")

# Initialize the Gemini Client
client = genai.Client(api_key=GEMINI_API_KEY)

# 2. Define Your Custom Tools (The Agent's "Hands")
# We use the free Jina AI reader to turn any website into clean Markdown
def scrape_website(url: str) -> str:
    """Scrapes the text content of a given URL. Use this to read web pages."""
    try:
        print(f"Agent is calling tool: scrape_website with URL: {url}")
        response = requests.get(f"https://r.jina.ai/{url}")
        response.raise_for_status()
        # Return only the first 10,000 characters to save context window space
        return response.text[:10000] 
    except Exception as e:
        return f"Tool Error - Failed to scrape website: {str(e)}"

# 3. Architect the Agent Logic (The "Brain")
def execute_agent(user_prompt: str) -> str:
    """Passes the user prompt and available tools to Gemini."""
    
    # Define the agent's persona and rules
    system_prompt = (
        "You are an autonomous data extraction agent. "
        "You have access to the 'scrape_website' tool. "
        "If the user asks you to extract data from a URL, you MUST use the tool to read the page first. "
        "Output your final findings clearly and concisely."
    )

    try:
        # The Gemini SDK handles the tool execution loop automatically when tools are provided
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=user_prompt,
            config=types.GenerateContentConfig(
                tools=[scrape_website], # Pass your custom Python functions here
                temperature=0.1,        # Low temperature for factual data extraction
                system_instruction=system_prompt
            )
        )
        return response.text
    except Exception as e:
        raise Exception(f"Agent execution failed: {str(e)}")

# 4. Define the API Endpoints (The "Mouth")
class TaskRequest(BaseModel):
    prompt: str

@app.post("/api/run-agent")
async def run_agent_endpoint(request: TaskRequest):
    """The endpoint your website will call to trigger the agent."""
    try:
        final_answer = execute_agent(request.prompt)
        return {
            "status": "success",
            "agent_response": final_answer
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))