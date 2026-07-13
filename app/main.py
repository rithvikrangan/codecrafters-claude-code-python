import argparse
import os
import sys
import json
import subprocess
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# the read tool execution
def execute_read_tool(tool_args):
    file_path = tool_args.get("file_path")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read() # Return the content as string
    except Exception as e:
        return f"Error reading file: {str(e)}"

def execute_write_tool(tool_args):
    file_path = tool_args.get("file_path")
    content = tool_args.get("content")          # ← content is inside tool_args

    if not file_path or content is None:
        return "Error: Missing file_path or content"

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"   # or just "File written successfully"
    except Exception as e:
        return f"Error writing file: {str(e)}"


def execute_bash_tool(tool_args):
    command = tool_args.get("command")

    try:
        result = subprocess.run(
            command, 
            shell=True,                    # Important for commands like ls, rm
            check=False,                   # Don't raise exception on non-zero exit
            capture_output=True, 
            text=True,
            timeout=10
        )
        
        output = result.stdout
        if result.stderr:
            output += "\nError: " + result.stderr
            return output.strip() if output else "Command executed successfully (no output)"
        
    except Exception as e:
        return f"Error executing command: {str(e)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    # 1. Start conversation with user's prompt
    messages=[{"role": "user", "content": args.p}]
    
    while True:
        #2. Call Model
        response = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages= messages,   #send full history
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
                    "required": ["file_path"],
                    "additionalProperties": False   # ← Add this
                    }
                }
                },
            {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                    },
                    "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                    }
                },
                "additionalProperties": False   # ← Add this
                }
            }
            },
            {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                    "type": "string",
                    "description": "The command to execute"
                    }
                },
                "additionalProperties": False   # ← Add this
                }
            }
            }],
        )

        #tool call
        message = response.choices[0].message
        messages.append(message) #save model reply

        # 3. If no tool call → final answer
        if not message.tool_calls:
            if message.content:
                print(message.content, end="")
            break

        # 4. If there is tool call → execute it
        for tool_call in message.tool_calls:
            # Tool call handling (your existing code)
            tool_name = tool_call.function.name
            tool_args_str = tool_call.function.arguments
            tool_args = json.loads(tool_args_str)

            if tool_name == "Read":
                result = execute_read_tool(tool_args)
            elif tool_name == "Write":
                result = execute_write_tool(tool_args)
            elif tool_name == "Bash":
                result = execute_bash_tool(tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            # Tell the model the result of the tool
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,      # Very important
                "content": result
            })


    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    
    #TODO: Uncomment the following line to pass the first stage
    # print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()
