import pandas as pd
import requests
import json
import re
import time
import argparse
import os
import certifi
import logging
import sys
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# --- DEFAULT CONFIGURATION ---
TIMEOUT_SECONDS = 240
MAX_RETRIES = 3
MAX_CHARS = 4000  # Limit input text to prevent the AI from choking
DEFAULT_LMSTUDIO_HOST = "192.168.46.240"
DEFAULT_LMSTUDIO_PORT = "1234"

# JSON schema used by LM Studio to force valid output
LMSTUDIO_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "kb_article",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "resolution": {"type": "string"}
            },
            "required": ["summary", "resolution"]
        }
    }
}

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("processing.log"),
        logging.StreamHandler()
    ]
)


def clean_input_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r'&\w+;|\xa0|\n|\r', ' ', str(text))
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    # TRUNCATION LOGIC: Cut off massive logs so the AI doesn't choke
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "... [TRUNCATED BY SCRIPT DUE TO LENGTH]"
    return text


def clean_output_text(text):
    """Make sure the AI output is plain text (no HTML tags, no extra whitespace)."""
    text = re.sub(r'<[^>]+>', ' ', str(text))
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def safe_name(value):
    """Turn a ticket number into a safe file name."""
    return re.sub(r'[^\w\-.]', '_', str(value))


def build_payload(config, prompt):
    if config["api_type"] == "lmstudio":
        # "/no_think" disables Qwen3's reasoning phase (faster, cleaner output)
        user_prompt = prompt + "\n\n/no_think" if config.get("no_think") else prompt
        return {
            "model": config["model"],
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0.1,
            "stream": False,
            "response_format": LMSTUDIO_SCHEMA
        }
    # Ollama
    return {
        "model": config["model"],
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1}
    }


def extract_text(config, response_json):
    if config["api_type"] == "lmstudio":
        text = response_json["choices"][0]["message"]["content"].strip()
    else:
        text = response_json.get("response", "").strip()

    # Remove any <think>...</think> block some models emit
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    # If there is still extra text around the JSON, grab the first {...} block
    if not text.startswith("{"):
        match = re.search(r'\{.*\}', text, flags=re.DOTALL)
        if match:
            text = match.group(0)
    return text


def log_failed(failed_file, ticket_number, ticket_name, reason):
    with open(failed_file, "a", encoding="utf-8") as f:
        f.write(f"{ticket_number} | {ticket_name} | {reason}\n")


def process_single_ticket(index, row, session, config, failed_file):
    ticket_number = clean_input_text(row.get('Ticket Number', f'TKT-{index}'))
    ticket_name = clean_input_text(row.get('Ticket Name', ''))
    description = clean_input_text(row.get('Description', ''))
    log_notes = clean_input_text(row.get('Log Notes', ''))

    if not description and not log_notes:
        logging.info(f"Ticket {ticket_number} has blank Description/Log Notes. Processing using Ticket Name...")
        description = "Not provided."
        log_notes = "Not provided."
    elif not description:
        description = "Not provided."
    elif not log_notes:
        log_notes = "Not provided."

    prompt = f"""
System: You are an expert IT service desk analyst creating entries for a technical Knowledge Base that an AI assistant will later search.
Analyze the provided ticket context carefully to extract the problem summary and how it was handled.
Write in plain text only. Do not use HTML, markdown, or bullet symbols.

### Ticket Context:
Ticket Name: {ticket_name}
Description: {description}
Log Notes: {log_notes}

### Strict Guidelines:
1. "summary": A clear 1-2 sentence description explaining the exact technical fault, error message, or user request.

2. "resolution": Summarize the actions taken to fix the issue, the root cause identified, or the advice/workaround provided to the customer as found in the Log Notes or Description.
   - Be specific (mention errors, conflicts, or steps taken if present).
   - If the log notes state that a fix was verified, or if troubleshooting details are present, synthesize them into a concise resolution statement.
   - ONLY use "No explicit resolution found in ticket logs" if the text is completely blank or offers zero context on what happened.

Output strictly in JSON format matching this schema:
{{
  "summary": "summary text",
  "resolution": "resolution text"
}}
"""

    payload = build_payload(config, prompt)

    for attempt in range(MAX_RETRIES):
        try:
            response = session.post(
                config["url"],
                json=payload,
                headers=config["headers"],
                timeout=TIMEOUT_SECONDS
            )
            response.raise_for_status()
            raw_output = extract_text(config, response.json())

            try:
                parsed_data = json.loads(raw_output)
                summary = clean_output_text(parsed_data.get("summary", "No summary"))
                resolution = clean_output_text(
                    parsed_data.get("resolution", "No explicit resolution found in ticket logs.")
                )
            except json.JSONDecodeError:
                logging.warning(f"Ticket #{ticket_number}: Failed to parse JSON. Will be logged as failed.")
                log_failed(failed_file, ticket_number, ticket_name, "JSON parse error")
                return None

            logging.info(f"SUCCESS - Ticket {ticket_number}: {ticket_name}")

            return {
                "ticket_number": ticket_number,
                "title": ticket_name,
                "summary": summary,
                "resolution": resolution
            }

        # Handle purely TIMEOUT errors (Ticket is too hard/long)
        except requests.exceptions.ReadTimeout:
            logging.warning(f"Read Timeout on Ticket {ticket_number}. AI took too long. Attempt {attempt + 1} of {MAX_RETRIES}.")
            if attempt == MAX_RETRIES - 1:
                logging.error(f"Ticket {ticket_number} skipped due to persistent timeouts.")
                log_failed(failed_file, ticket_number, ticket_name, "Timeout")
                return None

        # Handle physical CONNECTION errors (Server is offline / No Route to Host)
        except requests.exceptions.ConnectionError as e:
            logging.warning(f"Server connection lost on Ticket {ticket_number}. Attempt {attempt + 1} of {MAX_RETRIES}.")
            if attempt < MAX_RETRIES - 1:
                time.sleep(10)
            else:
                logging.error("FATAL: AI server is unreachable.")
                raise SystemExit(f"Halting execution to protect data. Server is down: {e}")

        # Handle any other request errors (e.g. 500 Internal Server Error)
        except requests.exceptions.RequestException as e:
            logging.warning(f"API Error on Ticket {ticket_number}: {e}")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, ticket_name, f"API error: {e}")
                return None

        except Exception as e:
            logging.error(f"Ticket {ticket_number} failed with an unexpected coding error: {e}")
            log_failed(failed_file, ticket_number, ticket_name, f"Unexpected error: {e}")
            return None


def format_entry(res):
    """Plain-text knowledge base entry."""
    return (
        f"Ticket Number: {res['ticket_number']}\n"
        f"Title: {res['title']}\n"
        f"Issue Summary: {res['summary']}\n"
        f"Resolution: {res['resolution']}\n"
    )


def write_entry(res, output_path, split):
    entry = format_entry(res)
    if split:
        file_path = os.path.join(output_path, f"{safe_name(res['ticket_number'])}.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(entry)
    else:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(entry + "\n" + "=" * 60 + "\n\n")


def load_processed(output_path, split):
    """Find tickets that were already written so the script can resume."""
    processed = set()
    if split:
        if os.path.isdir(output_path):
            processed = {os.path.splitext(n)[0] for n in os.listdir(output_path) if n.endswith(".txt")}
    elif os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            processed = set(re.findall(r'^Ticket Number:\s*(.+?)\s*$', f.read(), flags=re.MULTILINE))
    return processed


def ask_lmstudio_settings(args):
    """Ask for LM Studio IP, port and model (unless given as arguments)."""
    host = args.host
    if not host:
        host = input(f"LM Studio server IP [{DEFAULT_LMSTUDIO_HOST}]: ").strip() or DEFAULT_LMSTUDIO_HOST
    host = re.sub(r'^https?://', '', host).rstrip('/')

    port = args.port
    if not port:
        port = input(f"LM Studio server port [{DEFAULT_LMSTUDIO_PORT}]: ").strip() or DEFAULT_LMSTUDIO_PORT

    base_url = f"http://{host}:{port}"

    model = args.model
    if not model:
        # Try to list the models available on the server
        models = []
        try:
            r = requests.get(f"{base_url}/v1/models", timeout=10)
            r.raise_for_status()
            models = [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
        except Exception as e:
            logging.warning(f"Could not list models from {base_url}: {e}")

        if models:
            print("\nAvailable models:")
            for i, m in enumerate(models, 1):
                print(f"  {i}. {m}")
            while True:
                choice = input(f"Choose a model [1-{len(models)}] (default 1): ").strip() or "1"
                if choice.isdigit() and 1 <= int(choice) <= len(models):
                    model = models[int(choice) - 1]
                    break
                print("Invalid choice.")
        else:
            model = input("Enter model identifier (e.g. qwen/qwen3-4b): ").strip()

    return base_url, model


def main():
    parser = argparse.ArgumentParser(description="Convert helpdesk tickets into plain-text knowledge base files using Ollama or LM Studio.")
    parser.add_argument("input_file", help="CSV file containing tickets")
    parser.add_argument("--mode", choices=['remote', 'local', 'lmstudio'],
                        help="Bypass interactive prompt for automation")
    parser.add_argument("--host", help="LM Studio server IP (skips the prompt)")
    parser.add_argument("--port", help="LM Studio server port (skips the prompt)")
    parser.add_argument("--model", help="LM Studio model identifier (skips the prompt)")
    parser.add_argument("--split", action="store_true",
                        help="Write one .txt file per ticket instead of a single file")
    args = parser.parse_args()

    input_file = args.input_file
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    failed_file = f"failed_{base_name}.txt"

    if args.split:
        output_path = f"kb_{base_name}"
        os.makedirs(output_path, exist_ok=True)
    else:
        output_path = f"kb_{base_name}.txt"

    # --- ENVIRONMENT SELECTOR ---
    mode = args.mode
    if not mode:
        print("\n--- Select Processing Environment ---")
        print("1. Remote Secure Server (HTTPS + Nginx API Key)")
        print("2. Local Default Server (HTTP 127.0.0.1:11434 - No SSL)")
        print("3. LM Studio Server (HTTP, no SSL)")

        while True:
            choice = input("\nEnter 1, 2 or 3: ").strip()
            if choice == '1':
                mode = 'remote'
                break
            elif choice == '2':
                mode = 'local'
                break
            elif choice == '3':
                mode = 'lmstudio'
                break
            else:
                print("Invalid choice. Please enter 1, 2 or 3.")

    if mode == 'remote':
        logging.info("Initializing REMOTE environment...")
        config = {
            "api_type": "ollama",
            "url": os.getenv("OLLAMA_API"),
            "model": os.getenv("MODEL"),
            "headers": {
                "X-API-Key": os.getenv("API_KEY"),
                "Content-Type": "application/json"
            },
            "verify_ssl": certifi.where()
        }
    elif mode == 'lmstudio':
        logging.info("Initializing LM STUDIO environment...")
        base_url, model_name = ask_lmstudio_settings(args)
        logging.info(f"Using LM Studio at {base_url} with model '{model_name}'")
        config = {
            "api_type": "lmstudio",
            "url": f"{base_url}/v1/chat/completions",
            "model": model_name,
            "headers": {"Content-Type": "application/json"},
            "verify_ssl": False,
            "no_think": "qwen3" in model_name.lower()
        }
    else:
        logging.info("Initializing LOCAL environment...")
        config = {
            "api_type": "ollama",
            "url": "http://127.0.0.1:11434/api/generate",
            "model": os.getenv("MODEL", "llama3"),
            "headers": {"Content-Type": "application/json"},
            "verify_ssl": False
        }

    logging.info(f"Reading input file: {input_file}...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        logging.error(f"Could not find {input_file}")
        return

    total_tickets = len(df)
    processed_count = 0

    processed_tickets = load_processed(output_path, args.split)
    if processed_tickets:
        logging.info(f"Found {len(processed_tickets)} already processed tickets in '{output_path}'. Resuming progress...")

    logging.info(f"Starting processing for {total_tickets} tickets...")

    with requests.Session() as session:
        session.verify = config["verify_ssl"]

        try:
            for index, row in df.iterrows():
                raw_ticket = row.get('Ticket Number', f'TKT-{index}')
                ticket_number = clean_input_text(raw_ticket)

                done_key = safe_name(ticket_number) if args.split else ticket_number
                if done_key in processed_tickets:
                    continue

                logging.info(f"Processing ticket {index + 1} of {total_tickets}...")
                res = process_single_ticket(index, row, session, config, failed_file)

                if res:
                    write_entry(res, output_path, args.split)
                    processed_count += 1

        except KeyboardInterrupt:
            logging.warning("Process interrupted by user (Ctrl+C). Halting execution.")
            sys.exit(0)
        except SystemExit as e:
            logging.error(f"Script aborted automatically to protect data. Reason: {e}")
            sys.exit(1)

    logging.info(f"Processing Complete! Successfully processed and saved {processed_count} new records to '{output_path}'.")
    if os.path.exists(failed_file):
        logging.info(f"Some tickets failed. See '{failed_file}'. Re-run the script to retry them.")


if __name__ == "__main__":
    main()
