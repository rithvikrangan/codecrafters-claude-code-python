import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools = [{
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
                }
            }
            }],
    )

    #tool call
    if chat.choices[0].message.tool_calls:
        # Get the first tool call
        tool_call = chat.choices[0].message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args_str = tool_call.function.arguments   # This is a JSON string

        # Convert JSON string into Python dictionary
        tool_args = json.loads(tool_args_str)

        # For now, you can print to see what's happening (for debugging)
        #print(f"Tool called: {tool_name}", file=sys.stderr)
        #print(f"Arguments: {tool_args}", file=sys.stderr)

        if tool_name == "Read":
            file_path = tool_args["file_path"]
            try:
                with open(file_path, 'r') as f:
                    content = f.read()

                # This is the most important line for this stage
                print(content, end="")   # print raw content, no extra newline
            
            except Exception as e:
                print(f"Error reading file: {e}", file=sys.stderr)
    
    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    
    #TODO: Uncomment the following line to pass the first stage
    #print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()
