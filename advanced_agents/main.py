import argparse
import os
import sys
import json
import subprocess
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# ====================== TOOL EXECUTORS ======================
def execute_read_tool(tool_args):
    file_path = tool_args.get("file_path")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


def execute_write_tool(tool_args):
    file_path = tool_args.get("file_path")
    content = tool_args.get("content")

    if not file_path or content is None:
        return "Error: Missing file_path or content"

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


def execute_bash_tool(tool_args):
    command = tool_args.get("command")
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=30
        )

        output = result.stdout.strip()
        if result.stderr:
            output += "\nError: " + result.stderr.strip()

        if not output:
            if result.returncode == 0:
                output = "Command executed successfully (no output)"
            else:
                output = f"Command failed with exit code {result.returncode}"

        return output

    except Exception as e:
        return f"Error executing command: {str(e)}"


# Tool registry for easier extension later
TOOL_HANDLERS = {
    "Read": execute_read_tool,
    "Write": execute_write_tool,
    "Bash": execute_bash_tool,
}


# ====================== MAIN AGENT LOOP ======================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", required=True, help="Prompt for the agent")
    args = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Tool definitions
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string", "description": "The path to the file to read"}},
                    "required": ["file_path"],
                    "additionalProperties": False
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
                    "properties": {
                        "file_path": {"type": "string", "description": "The path of the file to write to"},
                        "content": {"type": "string", "description": "The content to write to the file"}
                    },
                    "required": ["file_path", "content"],
                    "additionalProperties": False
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
                    "properties": {"command": {"type": "string", "description": "The command to execute"}},
                    "required": ["command"],
                    "additionalProperties": False
                }
            }
        }
    ]

    messages = [{"role": "user", "content": args.p}]
    MAX_TURNS = 20
    turn = 0

    print(f"[DEBUG] Starting agent with prompt: {args.p[:150]}...", file=sys.stderr)

    while turn < MAX_TURNS:
        turn += 1
        print(f"[DEBUG] Turn {turn}/{MAX_TURNS}", file=sys.stderr)

        try:
            response = client.chat.completions.create(
                model="anthropic/claude-haiku-4.5",
                messages=messages,
                tools=tools,
            )
        except Exception as e:
            print(f"[ERROR] API call failed: {e}", file=sys.stderr)
            break

        message = response.choices[0].message
        messages.append(message)

        # No tool calls → final answer
        if not message.tool_calls:
            if message.content:
                print(message.content, end="")
            break

        # Execute tool calls
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            try:
                tool_args = json.loads(tool_call.function.arguments)
                handler = TOOL_HANDLERS.get(tool_name)

                if handler:
                    result = handler(tool_args)
                else:
                    result = f"Unknown tool: {tool_name}"
            except Exception as e:
                result = f"Tool execution error: {str(e)}"

            # Truncate very long outputs to protect context window
            result_str = str(result)
            if len(result_str) > 8000:
                result_str = result_str[:8000] + "\n... [output truncated]"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_str
            })

    if turn >= MAX_TURNS:
        print("\n[WARNING] Maximum turns reached. Agent stopped to prevent infinite loop.", file=sys.stderr)

    print("\n[DEBUG] Agent finished execution.", file=sys.stderr)


if __name__ == "__main__":
    main()