import pandas as pd
import requests
import json
import re
import html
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
TIMEOUT_SECONDS = 600
MAX_RETRIES = 3
MAX_CHARS = 5000          # Max characters per field (start and end are kept, middle is cut)
MAX_OUTPUT_TOKENS = 2500  # Cap on the length of the AI answer
NUM_CTX = 16384           # Context window requested from Ollama (LM Studio uses what you loaded)
DEFAULT_LMSTUDIO_HOST = "192.168.46.240"
DEFAULT_LMSTUDIO_PORT = "1234"

# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = """You are a senior IT service desk analyst writing entries for a technical Knowledge Base.
An AI assistant will later search these entries to help support agents and users, so every entry must be detailed, accurate and self-contained. Another engineer must be able to solve the same problem using only your entry, without ever seeing the original ticket.

RULES
1. Use ONLY information found in the ticket. Never invent steps, names, values, settings or causes. If something is not stated, leave the list empty or write "Not stated".
2. Preserve specifics EXACTLY as written. Never generalize or paraphrase them. Always keep:
   - report names, document names and file names
   - menu paths, page/screen names, tab names and button names
   - module names, field names, table names, object names and setting names, with their values
   - error messages and error codes (quote them verbatim)
   - commands, queries, scripts, formulas and URLs
   - version and build numbers
3. Do NOT summarize away detail. Completeness matters more than brevity. A long, detailed entry is better than a short one that loses information.
4. Steps: write every action that fixed the issue, in the order it was done, one action per item. Say where to navigate or click and which values to enter or select. If the ticket contains instructions, a how-to or a guide for the customer, convert all of it into steps.
5. Failed attempts: if the ticket shows something that was tried and did NOT work, record it in additional_notes, clearly marked as not working. Do not put it in the steps.
6. Remove noise: greetings, signatures, thanks, email headers, disclaimers, scheduling and meeting chatter. Do NOT include personal names, email addresses, phone numbers or credentials. Refer to roles instead ("the user", "the customer", "support").
7. The log notes are usually a chronological conversation. The final solution is normally near the end, so read to the end before writing the resolution.
8. Write plain text only. No HTML, no markdown, no numbering inside list items (numbering is added later).

FIELDS
- "problem": A detailed description of the issue or request: what the user was doing, what went wrong or what they needed, the symptoms, and the context (module, process, environment). Several sentences are fine.
- "error_messages": Every exact error message or code mentioned. Empty list if none.
- "affected_items": Every report, page, menu, module, table, field, document type, configuration or object involved, using the exact names from the ticket. Empty list if none.
- "root_cause": The identified cause, in specific terms. "Not stated" if the ticket does not say.
- "resolution_summary": 2-4 sentences describing what fixed the issue or what advice or workaround was given.
- "resolution_steps": The complete ordered step-by-step procedure to fix or perform the task. Empty list only if the ticket contains no actions at all.
- "additional_notes": Prerequisites, warnings, workarounds, limitations, things that did not work, how the fix was verified, follow-up actions, and related tickets or references. "Not stated" if none.
- "keywords": 5-12 search keywords or phrases a user might type when looking for this issue (include error codes, report names and module names).

Output strictly in JSON matching this schema:
{
  "problem": "text",
  "error_messages": ["text"],
  "affected_items": ["text"],
  "root_cause": "text",
  "resolution_summary": "text",
  "resolution_steps": ["text"],
  "additional_notes": "text",
  "keywords": ["text"]
}"""

# JSON schema used by LM Studio to force valid output
LMSTUDIO_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "kb_article",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string"},
                "error_messages": {"type": "array", "items": {"type": "string"}},
                "affected_items": {"type": "array", "items": {"type": "string"}},
                "root_cause": {"type": "string"},
                "resolution_summary": {"type": "string"},
                "resolution_steps": {"type": "array", "items": {"type": "string"}},
                "additional_notes": {"type": "string"},
                "keywords": {"type": "array", "items": {"type": "string"}}
            },
            "required": [
                "problem", "error_messages", "affected_items", "root_cause",
                "resolution_summary", "resolution_steps", "additional_notes", "keywords"
            ]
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

# Only real HTML tags are stripped, so text like <ItemNo> in an error message is kept
HTML_TAGS = r'(?:p|div|span|br|b|i|u|strong|em|ul|ol|li|table|thead|tbody|tr|td|th|a|font|h[1-6]|img|pre|code|blockquote|hr)'


def strip_html(text):
    text = re.sub(rf'(?i)<br\s*/?>|</(?:p|div|li|tr|h[1-6]|pre|blockquote)>', '\n', text)
    text = re.sub(r'(?i)<li(?:\s[^>]*)?>', '- ', text)
    text = re.sub(rf'(?i)</?{HTML_TAGS}(?:\s[^>]*)?/?>', ' ', text)
    return html.unescape(text).replace('\xa0', ' ')


def truncate_middle(text, limit):
    """Keep the start and (mostly) the end, because the resolution is usually at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    return text[:head] + "\n[... MIDDLE TRUNCATED BY SCRIPT DUE TO LENGTH ...]\n" + text[-tail:]


def clean_input_text(text, keep_lines=False, limit=None):
    if pd.isna(text):
        return ""
    text = strip_html(str(text)).replace('\r\n', '\n').replace('\r', '\n')
    if keep_lines:
        lines = [re.sub(r'[ \t]+', ' ', ln).strip() for ln in text.split('\n')]
        text = "\n".join(ln for ln in lines if ln)
    else:
        text = re.sub(r'\s+', ' ', text).strip()
    if limit:
        text = truncate_middle(text, limit)
    return text


def clean_output_text(text):
    """Make sure a piece of AI output is plain text (no HTML tags, no extra whitespace)."""
    text = strip_html(str(text))
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def as_text(value, default=""):
    if value is None:
        return default
    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    return clean_output_text(value) or default


def as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    items = []
    for v in value:
        s = clean_output_text(v)
        s = re.sub(r'^(\d+[.)]|[-*\u2022])\s+', '', s)  # remove numbering/bullets the model added
        if s and s.lower() not in ("not stated", "n/a", "none", "not provided"):
            items.append(s)
    return items


def safe_name(value):
    """Turn a ticket number into a safe file name."""
    return re.sub(r'[^\w\-.]', '_', str(value))


def build_payload(config, user_prompt):
    if config["api_type"] == "lmstudio":
        # "/no_think" disables Qwen3's reasoning phase (faster, cleaner output)
        if config.get("no_think"):
            user_prompt += "\n\n/no_think"
        return {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": False,
            "response_format": LMSTUDIO_SCHEMA
        }
    # Ollama
    return {
        "model": config["model"],
        "system": SYSTEM_PROMPT,
        "prompt": user_prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_ctx": NUM_CTX,
            "num_predict": MAX_OUTPUT_TOKENS
        }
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
    description = clean_input_text(row.get('Description', ''), keep_lines=True, limit=MAX_CHARS)
    log_notes = clean_input_text(row.get('Log Notes', ''), keep_lines=True, limit=MAX_CHARS)

    if not description and not log_notes:
        logging.info(f"Ticket {ticket_number} has blank Description/Log Notes. Processing using Ticket Name...")
        description = "Not provided."
        log_notes = "Not provided."
    elif not description:
        description = "Not provided."
    elif not log_notes:
        log_notes = "Not provided."

    user_prompt = f"""Create a detailed Knowledge Base entry from this ticket.

### Ticket Name:
{ticket_name}

### Description:
{description}

### Log Notes:
{log_notes}
"""

    payload = build_payload(config, user_prompt)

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
                parsed = json.loads(raw_output)
            except json.JSONDecodeError:
                logging.warning(f"Ticket #{ticket_number}: Failed to parse JSON. Will be logged as failed.")
                log_failed(failed_file, ticket_number, ticket_name, "JSON parse error")
                return None

            logging.info(f"SUCCESS - Ticket {ticket_number}: {ticket_name}")

            return {
                "ticket_number": ticket_number,
                "title": ticket_name,
                "problem": as_text(parsed.get("problem"), "Not stated"),
                "error_messages": as_list(parsed.get("error_messages")),
                "affected_items": as_list(parsed.get("affected_items")),
                "root_cause": as_text(parsed.get("root_cause"), "Not stated"),
                "resolution_summary": as_text(parsed.get("resolution_summary"), "Not stated"),
                "resolution_steps": as_list(parsed.get("resolution_steps")),
                "additional_notes": as_text(parsed.get("additional_notes"), "Not stated"),
                "keywords": as_list(parsed.get("keywords")),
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
    """Plain-text knowledge base entry. Empty sections are left out."""
    lines = [
        f"Ticket Number: {res['ticket_number']}",
        f"Title: {res['title']}",
        f"Problem: {res['problem']}",
    ]

    if res["error_messages"]:
        lines.append("Error Messages:")
        lines.extend(f"  - {m}" for m in res["error_messages"])

    if res["affected_items"]:
        lines.append("Affected Reports / Pages / Modules / Fields:")
        lines.extend(f"  - {m}" for m in res["affected_items"])

    if res["root_cause"].lower() != "not stated":
        lines.append(f"Root Cause: {res['root_cause']}")

    if res["resolution_summary"].lower() != "not stated":
        lines.append(f"Resolution Summary: {res['resolution_summary']}")

    if res["resolution_steps"]:
        lines.append("Resolution Steps:")
        lines.extend(f"  {i}. {s}" for i, s in enumerate(res["resolution_steps"], 1))

    if res["additional_notes"].lower() != "not stated":
        lines.append(f"Additional Notes: {res['additional_notes']}")

    if res["keywords"]:
        lines.append(f"Keywords: {', '.join(res['keywords'])}")

    return "\n".join(lines) + "\n"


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
    parser = argparse.ArgumentParser(description="Convert helpdesk tickets into detailed plain-text knowledge base files using Ollama or LM Studio.")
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
        output_path = f"kb_{base_name}_detailed"
        os.makedirs(output_path, exist_ok=True)
    else:
        output_path = f"kb_{base_name}_detailed.txt"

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
