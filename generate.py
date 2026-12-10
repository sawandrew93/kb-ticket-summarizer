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
from getpass import getpass
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# --- CONFIGURATION (override in .env) ---
# API_BASE_URL   remote HTTPS base URL, e.g. https://host/v1  (asked if missing)
# LOCAL_HOST     local server IP for HTTP mode                  (asked if missing)
# LOCAL_PORT     local server port for HTTP mode                (asked if missing)
# API_KEY        sent as "Authorization: Bearer <key>"
# MODEL          model identifier as the server reports it
# RESPONSE_FORMAT  json_schema | json_object | none   (default json_schema)
# NO_THINK       auto | true | false                    (default auto: on only for qwen3 models)
# MAX_OUTPUT_TOKENS  raise to 6000+ for reasoning models (DeepSeek-R1 etc.)
TIMEOUT_SECONDS = int(os.getenv("TIMEOUT_SECONDS", "600"))
MAX_RETRIES = 3
MAX_CHARS = 5000          # Max characters per field sent to the AI (start and end are kept)
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "2500"))
STEP_MIN_OVERLAP = 0.6    # A step is kept only if this share of its words appear in the ticket


# --- SYSTEM PROMPT ---
SYSTEM_PROMPT = """You are a data extraction tool for an IT service desk Knowledge Base. You do NOT write new content. You only copy and organize information that is already written in the ticket.

ABSOLUTE RULES
1. Use ONLY text found in the ticket. NEVER invent, guess, infer or add anything: no names, menus, reports, settings, steps or causes that are not written in the ticket.
2. If the ticket does not contain information for a field, return an empty list (or "Not stated" for text fields). Do not fill a field to look complete.
3. Copy names, values and messages EXACTLY as written in the ticket (same spelling and wording): report names, page and menu names, field names, error messages, codes, commands, file names.
4. Include ALL relevant detail from the ticket. Do not shorten steps or drop details.
5. Do NOT include greetings, signatures, thanks, email headers or scheduling chatter. Refer to roles instead ("the user", "support", "the customer").
5a. NEVER include sensitive information, even if it is written in the ticket. This means: passwords, PINs, usernames, login IDs, API keys, tokens, license or activation keys, security answers, personal names, email addresses, phone numbers, home or office addresses, ID numbers, bank account or card numbers, customer or company names, and IP addresses, server names or private URLs of customer systems. Where such a value is part of an instruction, describe it generically (for example "enter the password" or "log in with the user's account"). Text already marked [REDACTED], [EMAIL], [IP], [PHONE] or [CARD] must not be copied into your answer.
6. The log notes are usually a chronological conversation. The final solution is normally near the end, so read to the end first.
7. Plain text only. No HTML, no markdown, no numbering inside list items.

FIELDS
- "problem": What the user reported or needed, using the ticket's own wording as closely as possible. Include the symptoms and context that are stated, and any exact error messages, copied word for word.
- "resolution_steps": Every action or instruction given to solve the issue or perform the task, in the order stated in the ticket, one action per item, keeping the ticket's wording, names and values. Include steps and guides that support gave to the customer. Empty list if the ticket states no actions.
- "notes": Other relevant facts stated in the ticket: causes that are explicitly stated, prerequisites, warnings, things that were tried and did NOT work (mark them as not working), and confirmation that the fix worked. "Not stated" if none.

Output strictly in JSON matching this schema:
{
  "problem": "text",
  "resolution_steps": ["text"],
  "notes": "text"
}"""

# JSON schema (used only when RESPONSE_FORMAT=json_schema)
JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "kb_extract",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string"},
                "resolution_steps": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"}
            },
            "required": ["problem", "resolution_steps", "notes"]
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


# --- REDACTION: remove credentials and personal data in code, not only via the prompt ---
CRED_WORDS = (r'(?:password|passwd|pwd|passcode|pin|otp|secret|token|api[ _-]?key|access[ _-]?key|'
              r'license[ _-]?key|licence[ _-]?key|activation[ _-]?key|user[ _]?name|user[ _]?id|login(?:[ _]id)?)')


def luhn_ok(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _redact_card(m):
    digits = re.sub(r'\D', '', m.group(0))
    return '[CARD]' if 13 <= len(digits) <= 19 and luhn_ok(digits) else m.group(0)


def redact(text):
    """Mask credentials, emails, IPs, phone and card numbers before text is sent to or saved from the AI."""
    if not text:
        return text
    text = re.sub(r'(?i)\bbearer[ \t]+[A-Za-z0-9\-._~+/=]{8,}', 'Bearer [REDACTED]', text)
    # "password: xyz", "pwd = xyz", "token is xyz"  ->  value is masked
    text = re.sub(rf'(?i)\b({CRED_WORDS})\b([ \t]*(?::|=|\bis\b)[ \t]*)(\S+)', r'\1\2[REDACTED]', text)
    text = re.sub(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+', '[EMAIL]', text)
    text = re.sub(r'\b(?:\d[ -]?){12,18}\d\b', _redact_card, text)
    text = re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '[IP]', text)
    text = re.sub(r'(?i)\b(tel|phone|mobile|hp|whatsapp)\b([^\n\d+]{0,6})(\+?\d[\d \t().-]{6,}\d)', r'\1\2[PHONE]', text)
    text = re.sub(r'(?<!\w)\+\d[\d \t().-]{7,}\d', '[PHONE]', text)
    return text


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
    text = redact(strip_html(str(text)))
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


# --- VERIFICATION: remove steps that are not supported by the ticket ---
def norm(text):
    return re.sub(r'[^\w]+', ' ', str(text).lower()).strip()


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
    """One OpenAI-compatible payload that works for LM Studio, Ollama /v1, DeepSeek, etc."""
    if config["no_think"]:
        user_prompt += "\n\n/no_think"   # Qwen3 only: skips the reasoning phase

    payload = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": False,
    }
    if config["response_format"] == "json_schema":
        payload["response_format"] = JSON_SCHEMA_FORMAT
    elif config["response_format"] == "json_object":
        payload["response_format"] = {"type": "json_object"}
    return payload


def extract_text(response_json):
    text = (response_json["choices"][0]["message"].get("content") or "").strip()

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
    ticket_name = redact(clean_input_text(row.get('Ticket Name', '')))

    # Redaction happens BEFORE anything is sent to the AI server
    description = redact(clean_input_text(row.get('Description', ''), keep_lines=True, limit=MAX_CHARS))
    log_notes = redact(clean_input_text(row.get('Log Notes', ''), keep_lines=True, limit=MAX_CHARS))

    if not description and not log_notes:
        logging.info(f"Ticket {ticket_number} has blank Description/Log Notes. Processing using Ticket Name...")

    user_prompt = f"""Extract the Knowledge Base information from this ticket. Copy only what is written in it. Respond with JSON only.

### Ticket Name:
{ticket_name}

### Description:
{description or "Not provided."}

### Log Notes:
{log_notes or "Not provided."}
"""

    # Everything the AI was allowed to see. Its steps are checked against this.
    source_words = set(norm(f"{ticket_name}\n{description}\n{log_notes}").split())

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
            raw_output = extract_text(response.json())

            try:
                parsed = json.loads(raw_output)
            except json.JSONDecodeError:
                logging.warning(f"Ticket #{ticket_number}: Failed to parse JSON. Will be logged as failed.")
                log_failed(failed_file, ticket_number, ticket_name, "JSON parse error")
                return None

            logging.info(f"SUCCESS - Ticket {ticket_number}: {ticket_name}")

            return {
                "ticket_number": ticket_number,   # copied from the CSV, not AI-generated
                "title": ticket_name,             # copied from the CSV, not AI-generated
                "problem": as_text(parsed.get("problem"), "Not stated"),
                "resolution_steps": keep_if_supported(
                    as_list(parsed.get("resolution_steps")), source_words, ticket_number),
                "notes": as_text(parsed.get("notes"), "Not stated"),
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

        # Handle HTTP errors (bad key, unsupported response_format, server errors)
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in (401, 403):
                raise SystemExit(f"Authentication failed (HTTP {status}). Check API_KEY.")
            if status == 400 and "response_format" in payload:
                # Server does not support this response_format: drop it for this and all later tickets
                logging.warning("Server rejected response_format. Retrying without it.")
                payload.pop("response_format")
                config["response_format"] = "none"
                continue
            logging.warning(f"API Error on Ticket {ticket_number}: {e}")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, ticket_name, f"API error: {e}")
                return None

        # Handle any other request errors
        except requests.exceptions.RequestException as e:
            logging.warning(f"API Error on Ticket {ticket_number}: {e}")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, ticket_name, f"API error: {e}")
                return None

        except Exception as e:
            logging.error(f"Ticket {ticket_number} failed with an unexpected coding error: {e}")
            log_failed(failed_file, ticket_number, ticket_name, f"Unexpected error: {e}")
            return None

    log_failed(failed_file, ticket_number, ticket_name, "Failed after all retries")
    return None


def format_entry(res):
    """Plain-text knowledge base entry with exactly 5 parts."""
    lines = [
        f"Ticket Number: {res['ticket_number']}",
        f"Title: {res['title']}",
        f"Problem: {res['problem']}",
    ]

    if res["resolution_steps"]:
        lines.append("Resolution Steps:")
        lines.extend(f"  {i}. {s}" for i, s in enumerate(res["resolution_steps"], 1))
    else:
        lines.append("Resolution Steps: Not stated")

    lines.append(f"Notes: {res['notes']}")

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


def list_models(base_url, headers):
    """Ask the server which models it offers (works on any OpenAI-compatible API)."""
    try:
        r = requests.get(f"{base_url}/models", headers=headers, timeout=15, verify=certifi.where())
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
    except Exception as e:
        logging.warning(f"Could not list models from {base_url}: {e}")
        return []


def ask_required(prompt):
    """Keep asking until the user types something."""
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("This value is required.")


def resolve_settings(args):
    """Base URL, API key and model: command line > .env > prompt."""
    local = False
    base_url = args.base_url
    if not base_url:
        print("\n--- Select server ---")
        print("1. Remote HTTPS")
        print("2. Local HTTP (no SSL)")
        while True:
            choice = input("Enter 1 or 2: ").strip()
            if choice in ("1", "2"):
                break
            print("Invalid choice. Please enter 1 or 2.")
        if choice == "1":
            base_url = os.getenv("API_BASE_URL") or ask_required("API base URL (e.g. https://host/v1): ")
        else:
            host = os.getenv("LOCAL_HOST") or ask_required("Local server IP: ")
            host = re.sub(r'^https?://', '', host).rstrip('/')
            port = os.getenv("LOCAL_PORT") or ask_required("Local server port: ")
            base_url = f"http://{host}:{port}/v1"
            local = True
    base_url = base_url.rstrip('/')
    # Never send the remote key from .env over plain http
    local = local or base_url.startswith("http://")

    api_key = args.api_key
    if api_key is None and not local:
        api_key = os.getenv("API_KEY")
    if api_key is None:
        api_key = getpass("API key (leave empty if none): ").strip()

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    model = args.model or os.getenv("MODEL")
    if not model:
        models = list_models(base_url, headers)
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
            model = input("Enter model identifier: ").strip()

    return base_url, headers, model


def main():
    parser = argparse.ArgumentParser(description="Convert helpdesk tickets into plain-text knowledge base files using any OpenAI-compatible API (LM Studio, Ollama /v1, DeepSeek, Huawei Cloud, ...).")
    parser.add_argument("input_file", help="CSV file containing tickets")
    parser.add_argument("--base-url", help="API base URL, e.g. https://llm.vanguardmm.com/v1 (overrides API_BASE_URL)")
    parser.add_argument("--api-key", help="API key (overrides API_KEY; prefer .env so it stays out of shell history)")
    parser.add_argument("--model", help="Model identifier (overrides MODEL)")
    parser.add_argument("--response-format", choices=["json_schema", "json_object", "none"],
                        help="Structured output mode (overrides RESPONSE_FORMAT)")
    parser.add_argument("--split", action="store_true",
                        help="Write one .txt file per ticket instead of a single file")
    args = parser.parse_args()

    input_file = args.input_file
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    failed_file = f"failed_{base_name}.txt"

    if args.split:
        output_path = f"kb_{base_name}_final"
        os.makedirs(output_path, exist_ok=True)
    else:
        output_path = f"kb_{base_name}_final.txt"

    base_url, headers, model_name = resolve_settings(args)

    response_format = (args.response_format or os.getenv("RESPONSE_FORMAT", "json_schema")).lower()
    no_think_setting = os.getenv("NO_THINK", "auto").lower()
    no_think = ("qwen3" in model_name.lower()) if no_think_setting == "auto" else no_think_setting == "true"

    logging.info(f"Using {base_url} with model '{model_name}' (response_format={response_format}, no_think={no_think})")
    config = {
        "url": f"{base_url}/chat/completions",
        "model": model_name,
        "headers": headers,
        "response_format": response_format,
        "no_think": no_think,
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
        session.verify = certifi.where() if base_url.startswith("https") else False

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
