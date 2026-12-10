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
MAX_CHARS = 5000          # Max characters per field sent to the AI (start and end are kept)
MAX_OUTPUT_TOKENS = 2500  # Cap on the length of the AI answer
NUM_CTX = 16384           # Context window requested from Ollama (LM Studio uses what you loaded)
STEP_MIN_OVERLAP = 0.6    # A step is kept only if this share of its words appear in the ticket
DEFAULT_LMSTUDIO_HOST = "192.168.46.240"
DEFAULT_LMSTUDIO_PORT = "1234"

# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = """You are a data extraction tool for an IT service desk Knowledge Base. You do NOT write new content. You only copy and organize information that is already written in the ticket.

ABSOLUTE RULES
1. Use ONLY text found in the ticket. NEVER invent, guess, infer or add anything: no names, menus, reports, settings, steps or causes that are not written in the ticket.
2. If a field has nothing in the ticket, return an empty list (or "Not stated" for text fields). An empty field is correct and expected. Do not fill it to look complete.
3. Copy names and messages EXACTLY as written in the ticket (same spelling and wording): report names, page and menu names, field names, error messages, codes, commands, file names, values.
4. Include ALL relevant detail from the ticket. Do not shorten steps or drop details.
5. Do NOT include greetings, signatures, thanks, email headers, scheduling chatter, personal names, email addresses, phone numbers or passwords. Refer to roles instead ("the user", "support").
6. The log notes are usually a chronological conversation. The final solution is normally near the end, so read to the end first.
7. Plain text only. No HTML, no markdown, no numbering inside list items.

FIELDS
- "problem": What the user reported or needed, using the ticket's own wording as closely as possible. Include symptoms and context that are stated.
- "error_messages": Each error message or error code that appears in the ticket, copied word for word. Empty list if none.
- "items_mentioned": Each report, page, screen, menu path, module, table, field or setting that is explicitly named in the ticket, copied exactly. Do not add related items that are not named. Empty list if none.
- "resolution_steps": Every action or instruction given to solve the issue or perform the task, in the order stated in the ticket, one action per item, keeping the ticket's wording and values. Include steps and guides that support gave to the customer. Empty list if the ticket states no actions.
- "notes": Other relevant facts stated in the ticket: causes that are explicitly stated, prerequisites, warnings, things that were tried and did NOT work (mark them as not working), and confirmation that the fix worked. "Not stated" if none.

Output strictly in JSON matching this schema:
{
  "problem": "text",
  "error_messages": ["text"],
  "items_mentioned": ["text"],
  "resolution_steps": ["text"],
  "notes": "text"
}"""

# JSON schema used by LM Studio to force valid output
LMSTUDIO_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "kb_extract",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string"},
                "error_messages": {"type": "array", "items": {"type": "string"}},
                "items_mentioned": {"type": "array", "items": {"type": "string"}},
                "resolution_steps": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"}
            },
            "required": ["problem", "error_messages", "items_mentioned", "resolution_steps", "notes"]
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


# --- VERIFICATION: remove anything the AI wrote that is not in the ticket ---
def norm(text):
    """Lowercase and reduce to words so small punctuation/spacing differences do not matter."""
    return re.sub(r'[^\w]+', ' ', str(text).lower()).strip()


def keep_if_verbatim(items, source_norm, label, ticket_number):
    """Keep only items whose exact text appears in the ticket."""
    padded_source = f" {source_norm} "
    kept = []
    for item in items:
        n = norm(item)
        if n and f" {n} " in padded_source:
            kept.append(item)
        else:
            logging.warning(f"Ticket {ticket_number}: removed {label} not found in ticket: {item!r}")
    return kept


def keep_if_supported(steps, source_words, ticket_number):
    """Keep only steps where most meaningful words appear in the ticket."""
    kept = []
    for step in steps:
        words = [w for w in norm(step).split() if len(w) >= 4]
        if not words:
            kept.append(step)
            continue
        overlap = sum(1 for w in words if w in source_words) / len(words)
        if overlap >= STEP_MIN_OVERLAP:
            kept.append(step)
        else:
            logging.warning(f"Ticket {ticket_number}: removed step not supported by ticket ({overlap:.0%} match): {step!r}")
    return kept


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
            "temperature": 0,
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
            "temperature": 0,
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

    # Full text (kept for the "original ticket text" section of the output)
    description_full = clean_input_text(row.get('Description', ''), keep_lines=True)
    log_notes_full = clean_input_text(row.get('Log Notes', ''), keep_lines=True)

    # Text actually sent to the AI (long text is shortened in the middle)
    description = truncate_middle(description_full, MAX_CHARS)
    log_notes = truncate_middle(log_notes_full, MAX_CHARS)

    if not description and not log_notes:
        logging.info(f"Ticket {ticket_number} has blank Description/Log Notes. Processing using Ticket Name...")
        description_ai = "Not provided."
        log_notes_ai = "Not provided."
    else:
        description_ai = description or "Not provided."
        log_notes_ai = log_notes or "Not provided."

    user_prompt = f"""Extract the Knowledge Base information from this ticket. Copy only what is written in it.

### Ticket Name:
{ticket_name}

### Description:
{description_ai}

### Log Notes:
{log_notes_ai}
"""

    # Everything the AI was allowed to see. Its answer is checked against this.
    source_text = f"{ticket_name}\n{description}\n{log_notes}"
    source_norm = norm(source_text)
    source_words = set(source_norm.split())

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
                "error_messages": keep_if_verbatim(
                    as_list(parsed.get("error_messages")), source_norm, "error message", ticket_number),
                "items_mentioned": keep_if_verbatim(
                    as_list(parsed.get("items_mentioned")), source_norm, "item", ticket_number),
                "resolution_steps": keep_if_supported(
                    as_list(parsed.get("resolution_steps")), source_words, ticket_number),
                "notes": as_text(parsed.get("notes"), "Not stated"),
                "original_description": description_full,
                "original_log_notes": log_notes_full,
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


def format_entry(res, include_original):
    """Plain-text knowledge base entry. Empty sections are left out."""
    lines = [
        f"Ticket Number: {res['ticket_number']}",
        f"Title: {res['title']}",
        f"Problem: {res['problem']}",
    ]

    if res["error_messages"]:
        lines.append("Error Messages:")
        lines.extend(f"  - {m}" for m in res["error_messages"])

    if res["items_mentioned"]:
        lines.append("Reports / Pages / Items Mentioned In Ticket:")
        lines.extend(f"  - {m}" for m in res["items_mentioned"])

    if res["resolution_steps"]:
        lines.append("Resolution Steps:")
        lines.extend(f"  {i}. {s}" for i, s in enumerate(res["resolution_steps"], 1))

    if res["notes"].lower() != "not stated":
        lines.append(f"Notes: {res['notes']}")

    if include_original:
        if res["original_description"]:
            lines.append("")
            lines.append("Original Ticket Description:")
            lines.append(res["original_description"])
        if res["original_log_notes"]:
            lines.append("")
            lines.append("Original Ticket Log Notes:")
            lines.append(res["original_log_notes"])

    return "\n".join(lines) + "\n"


def write_entry(res, output_path, split, include_original):
    entry = format_entry(res, include_original)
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
    parser = argparse.ArgumentParser(description="Convert helpdesk tickets into verified plain-text knowledge base files using Ollama or LM Studio.")
    parser.add_argument("input_file", help="CSV file containing tickets")
    parser.add_argument("--mode", choices=['remote', 'local', 'lmstudio'],
                        help="Bypass interactive prompt for automation")
    parser.add_argument("--host", help="LM Studio server IP (skips the prompt)")
    parser.add_argument("--port", help="LM Studio server port (skips the prompt)")
    parser.add_argument("--model", help="LM Studio model identifier (skips the prompt)")
    parser.add_argument("--split", action="store_true",
                        help="Write one .txt file per ticket instead of a single file")
    parser.add_argument("--no-original", action="store_true",
                        help="Do not append the original ticket Description and Log Notes to each entry")
    args = parser.parse_args()

    include_original = not args.no_original

    input_file = args.input_file
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    failed_file = f"failed_{base_name}.txt"

    if args.split:
        output_path = f"kb_{base_name}_verified"
        os.makedirs(output_path, exist_ok=True)
    else:
        output_path = f"kb_{base_name}_verified.txt"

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
                    write_entry(res, output_path, args.split, include_original)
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
