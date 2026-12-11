"""
Turn solved Odoo helpdesk tickets into reusable knowledge-base entries.

Pipeline per ticket:
  1. Clean the raw text in code (HTML, greetings, sign-offs, auto-replies, duplicated
     description, personal data).
  2. Ask an OpenAI-compatible LLM to turn the cleaned conversation into a general,
     self-contained entry: problem, cause, resolution steps, notes.
  3. Drop any step that is not supported by the ticket text.
  4. Append the entry to a plain .txt file.
"""
import argparse
import html
import json
import logging
import os
import re
import sys
import time
from getpass import getpass

import certifi
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION (override in .env) ---
# API_BASE_URL, LOCAL_HOST, LOCAL_PORT, API_KEY, MODEL, RESPONSE_FORMAT (json_schema|json_object|none),
# NO_THINK (auto|true|false), MAX_OUTPUT_TOKENS, TIMEOUT_SECONDS
TIMEOUT_SECONDS = int(os.getenv("TIMEOUT_SECONDS", "600"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "2500"))
MAX_RETRIES = 3
MAX_CHARS = 6000          # per field sent to the AI (start and end are kept)
MIN_OVERLAP = 0.5         # a step is kept only if this share of its words appear in the ticket

# Column names in the Odoo export
COL_NUMBER = "Ticket Number"
COL_TITLE = "Ticket Name"
COL_DESC = "Description"
COL_NOTES = "Log Notes"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("processing.log"), logging.StreamHandler()],
)

# --- PROMPT ---
SYSTEM_PROMPT = """You convert a solved IT service-desk ticket (SAP / ERP support) into a reusable knowledge-base entry. Support staff will later search this knowledge base to solve SIMILAR tickets, so the entry must be general, clear and understandable by someone who has never seen the ticket.

RULES
1. Use ONLY information found in the ticket. Never invent or assume causes, menus, settings, reports or steps.
2. Do not copy the conversation. Reword replies into clear, imperative steps (for example "Run transaction F-44 and select the open items to clear"). Keep exact technical names as written in the ticket: transaction codes, app and menu names, report names, field names, configuration names and error messages.
3. Generalize. Refer to roles ("the user", "support", "the customer"), never to people. Never write a person's name, not even as an example or in brackets. Replace one-off values (specific document numbers, G/L accounts, material or order numbers, dates, user IDs) with a generic description such as "the journal entry that caused the difference". Standard system identifiers (transaction codes, app names) stay.
4. Never include sensitive data: passwords, logins, keys, tokens, personal names, emails, phone numbers, addresses, customer or company names, IPs, server names or private URLs. Text marked [REDACTED], [EMAIL], [IP], [PHONE] or [CARD] must not be copied.
5. Resolution steps are the actions that actually solved the issue, in order, one action per item. If something was tried and did NOT work, do not put it in the steps; mention it in notes as "Did not work: ...". If the ticket was not resolved or contains no solution, return an empty list.
6. The ticket is a chronological conversation; the final solution is usually near the end. Read it all.
7. Plain text only: no HTML, no markdown, no numbering inside items.

FIELDS
- problem: What the user needed or reported, with symptoms, context and exact error messages.
- cause: The root cause, only if the ticket states it. Otherwise "Not stated".
- resolution_steps: See rule 5.
- notes: Prerequisites, warnings, workarounds, things that did not work, confirmation that the fix worked. "Not stated" if none.

Output strictly JSON:
{"problem": "text", "cause": "text", "resolution_steps": ["text"], "notes": "text"}"""

JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "kb_extract",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string"},
                "cause": {"type": "string"},
                "resolution_steps": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
            },
            "required": ["problem", "cause", "resolution_steps", "notes"],
        },
    },
}

# --- TEXT CLEANING ---
# Only real HTML tags are removed, so text like <ItemNo> in an error message is kept.
HTML_TAGS = r"(?:p|div|span|br|b|i|u|strong|em|ul|ol|li|table|thead|tbody|tr|td|th|a|font|h[1-6]|img|pre|code|blockquote|hr)"


def strip_html(text):
    text = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|tr|h[1-6]|pre|blockquote)>", "\n", text)
    text = re.sub(r"(?i)<li(?:\s[^>]*)?>", "- ", text)
    text = re.sub(rf"(?i)</?{HTML_TAGS}(?:\s[^>]*)?/?>", " ", text)
    return html.unescape(text).replace("\xa0", " ")


def to_lines(value):
    """Raw cell -> list of clean, non-empty lines."""
    if value is None or pd.isna(value):
        return []
    text = strip_html(str(value)).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"Other Information\s*", "\nOther Information\n", text)   # Odoo glues this block to the text
    text = re.sub(r"(?<=[a-z0-9)])\.(?=[A-Z])", ". ", text)                 # "documents.Select" -> "documents. Select"
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return [ln for ln in lines if ln]


# Whole lines that carry no knowledge (auto-replies, ticket metadata). Edit freely.
DROP_LINE = re.compile("|".join([
    r"your ticket has been received",
    r"we have received your support request",
    r"support ticket no",
    r"now under investigation",
    r"^other information$",
    r"^date and time incident occurred",
]), re.I)

# Courtesy sentences removed from inside a message (the rest of the message is kept).
PLEASANTRIES = re.compile(
    r"[^.!?\n]*\b(?:feel free to (?:let us know|contact|reach)|kindly confirm if|"
    r"let us know if you (?:have|need)|so that we can close|please confirm if (?:the )?(?:solution|issue))"
    r"[^.!?\n]*[.!?]?", re.I)


GREETING = re.compile(
    r"^(?i:hi|hello|dear)\s+(?:(?i:all|team|everyone|there)|"
    r"(?:(?:Mr|Ms|Mrs|Miss|Dr)\.?\s+)?[A-Z][\w.'-]*(?:[\s/&,]+(?:and\s+)?[A-Z][\w.'-]*){0,3})\s*,\s*")


SIGNOFF = re.compile(
    r"(?:(?<=[.!?)])|^)\s*(?i:(?:best |kind |warm )?(?:regards|thanks|thank you|sincerely))\b"
    r"[,.! ]*(?:[A-Z][a-z.'-]+ ?){0,3}$")


def clean_message(line):
    line = PLEASANTRIES.sub("", line)
    line = GREETING.sub("", line.strip())
    previous = None
    while previous != line:
        previous = line
        line = SIGNOFF.sub("", line).strip()
    return line.strip()


# --- REDACTION (done in code, before anything is sent to the AI) ---
CRED_WORDS = (r"(?:password|passwd|pwd|pw|passcode|pin|otp|secret|token|api[ _-]?key|access[ _-]?key|"
              r"license[ _-]?key|licence[ _-]?key|activation[ _-]?key|user[ _]?name|user[ _]?id|login(?:[ _]id)?)")


def redact(text):
    if not text:
        return text
    text = re.sub(r"(?i)\bbearer[ \t]+[A-Za-z0-9\-._~+/=]{8,}", "Bearer [REDACTED]", text)
    text = re.sub(rf"(?i)\b({CRED_WORDS})\b([ \t]*(?::|=|\bis\b)[ \t]*)(\S+)", r"\1\2[REDACTED]", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", text)
    text = re.sub(r"\b(?:\d[ -]?){13,19}\b", "[CARD]", text)
    text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[IP]", text)
    text = re.sub(r"(?<!\w)\+\d[\d \t().-]{7,}\d", "[PHONE]", text)
    return text


def norm(text):
    return re.sub(r"[^\w]+", " ", str(text).lower()).strip()


def truncate_middle(text, limit):
    """Keep the start and mostly the end, because the solution is usually at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + "\n[... MIDDLE TRUNCATED ...]\n" + text[-(limit - head):]


def prepare_ticket(row):
    """Return (title, description, conversation) as clean, redacted text."""
    title = redact(" ".join(to_lines(row.get(COL_TITLE))))

    raw_desc = to_lines(row.get(COL_DESC))
    desc_norm = norm(" ".join(raw_desc))
    desc_lines = []
    for ln in raw_desc:
        ln = re.sub(r"^Description(?=[A-Z])", "", ln)       # Odoo glues the field label to the text
        if not DROP_LINE.search(ln):
            ln = clean_message(ln)
            if ln:
                desc_lines.append(ln)

    note_lines = []
    for ln in to_lines(row.get(COL_NOTES)):
        # The first log note often repeats the description: skip lines already in it
        if len(ln) > 20 and norm(ln) in desc_norm:
            continue
        if DROP_LINE.search(ln):
            continue
        ln = clean_message(ln)
        if ln:
            note_lines.append(ln)

    description = truncate_middle(redact("\n".join(desc_lines)), MAX_CHARS)
    conversation = truncate_middle(redact("\n".join(note_lines)), MAX_CHARS)
    return title, description, conversation


# --- AI OUTPUT CLEANING ---
def tidy(text):
    """Plain single-line text: no HTML, no literal '\\n', odd hyphens/spaces normalised, redacted."""
    text = strip_html(str(text)).replace("\\n", " ")
    text = text.replace("\u2011", "-").replace("\u2010", "-").replace("\u202f", " ")
    return re.sub(r"\s+", " ", redact(text)).strip()


def as_text(value, default="Not stated"):
    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    return tidy(value or "") or default


def as_list(value):
    if isinstance(value, str):
        value = [value]
    items = []
    for v in value or []:
        # The model sometimes packs several steps into one item separated by \n: split them
        for part in re.split(r"\\n|\n", str(v)):
            s = tidy(part)
            s = re.sub(r"^(\d+[.)]|[-*\u2022])\s+", "", s)   # numbering the model added
            if s and s.lower() not in ("not stated", "n/a", "none", "not provided"):
                items.append(s)
    return items


def keep_if_supported(items, source_words, ticket_number):
    """Drop items whose meaningful words mostly do not appear in the ticket (likely invented)."""
    kept = []
    for item in items:
        words = [w for w in norm(item).split() if len(w) >= 4]
        overlap = sum(w in source_words for w in words) / len(words) if words else 1.0
        if overlap >= MIN_OVERLAP:
            kept.append(item)
        else:
            logging.warning(f"Ticket {ticket_number}: removed unsupported item ({overlap:.0%}): {item!r}")
    return kept


# --- AI CALL ---
def build_payload(config, user_prompt):
    if config["no_think"]:
        user_prompt += "\n\n/no_think"   # Qwen3 only: skips the reasoning phase
    payload = {
        "model": config["model"],
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user_prompt}],
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": False,
    }
    if config["response_format"] == "json_schema":
        payload["response_format"] = JSON_SCHEMA_FORMAT
    elif config["response_format"] == "json_object":
        payload["response_format"] = {"type": "json_object"}
    return payload


def extract_json_text(response_json):
    text = (response_json["choices"][0]["message"].get("content") or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            text = match.group(0)
    return text


def log_failed(failed_file, ticket_number, title, reason):
    with open(failed_file, "a", encoding="utf-8") as f:
        f.write(f"{ticket_number} | {title} | {reason}\n")


def process_ticket(index, row, session, config, failed_file):
    ticket_number = " ".join(to_lines(row.get(COL_NUMBER))) or f"TKT-{index}"
    title, description, conversation = prepare_ticket(row)

    if not description and not conversation:
        logging.warning(f"Ticket {ticket_number}: nothing left after cleaning. Skipped.")
        log_failed(failed_file, ticket_number, title, "No content after cleaning")
        return None

    user_prompt = f"""Write the knowledge-base entry for this ticket. Respond with JSON only.

### Ticket Name:
{title}

### Description:
{description or "Not provided."}

### Conversation (oldest first):
{conversation or "Not provided."}
"""
    source_words = set(norm(f"{title}\n{description}\n{conversation}").split())
    payload = build_payload(config, user_prompt)

    for attempt in range(MAX_RETRIES):
        try:
            response = session.post(config["url"], json=payload, headers=config["headers"],
                                    timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            try:
                parsed = json.loads(extract_json_text(response.json()))
            except json.JSONDecodeError:
                logging.warning(f"Ticket {ticket_number}: could not parse JSON.")
                log_failed(failed_file, ticket_number, title, "JSON parse error")
                return None

            logging.info(f"SUCCESS - Ticket {ticket_number}: {title}")
            return {
                "ticket_number": ticket_number,   # from the CSV, not AI-generated
                "title": title,
                "problem": as_text(parsed.get("problem")),
                "cause": as_text(parsed.get("cause")),
                "resolution_steps": keep_if_supported(as_list(parsed.get("resolution_steps")),
                                                      source_words, ticket_number),
                "notes": as_text(parsed.get("notes")),
            }

        except requests.exceptions.ReadTimeout:
            logging.warning(f"Timeout on ticket {ticket_number} (attempt {attempt + 1}/{MAX_RETRIES}).")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, title, "Timeout")
                return None

        except requests.exceptions.ConnectionError as e:
            logging.warning(f"Connection lost on ticket {ticket_number} (attempt {attempt + 1}/{MAX_RETRIES}).")
            if attempt < MAX_RETRIES - 1:
                time.sleep(10)
            else:
                raise SystemExit(f"AI server is unreachable: {e}")

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in (401, 403):
                raise SystemExit(f"Authentication failed (HTTP {status}). Check API_KEY.")
            if status == 400 and "response_format" in payload:
                logging.warning("Server rejected response_format. Retrying without it.")
                payload.pop("response_format")
                config["response_format"] = "none"
                continue
            logging.warning(f"API error on ticket {ticket_number}: {e}")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, title, f"API error: {e}")
                return None

        except requests.exceptions.RequestException as e:
            logging.warning(f"API error on ticket {ticket_number}: {e}")
            if attempt == MAX_RETRIES - 1:
                log_failed(failed_file, ticket_number, title, f"API error: {e}")
                return None

        except Exception as e:
            logging.error(f"Ticket {ticket_number} failed unexpectedly: {e}")
            log_failed(failed_file, ticket_number, title, f"Unexpected error: {e}")
            return None

    log_failed(failed_file, ticket_number, title, "Failed after all retries")
    return None


# --- OUTPUT ---
def format_entry(res):
    lines = [
        f"Ticket Number: {res['ticket_number']}",
        f"Title: {res['title']}",
        f"Problem: {res['problem']}",
        f"Cause: {res['cause']}",
    ]
    if res["resolution_steps"]:
        lines.append("Resolution Steps:")
        lines.extend(f"  {i}. {s}" for i, s in enumerate(res["resolution_steps"], 1))
    else:
        lines.append("Resolution Steps: Not stated")
    lines.append(f"Notes: {res['notes']}")
    return "\n".join(lines) + "\n"


def write_entry(res, txt_path):
    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(format_entry(res) + "\n" + "=" * 60 + "\n\n")


def load_processed(txt_path):
    """Ticket numbers already written, so an interrupted run can resume."""
    if not os.path.exists(txt_path):
        return set()
    with open(txt_path, "r", encoding="utf-8") as f:
        return set(re.findall(r"^Ticket Number:\s*(.+?)\s*$", f.read(), flags=re.MULTILINE))


# --- SERVER SETTINGS ---
def list_models(base_url, headers):
    try:
        r = requests.get(f"{base_url}/models", headers=headers, timeout=15, verify=certifi.where())
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
    except Exception as e:
        logging.warning(f"Could not list models from {base_url}: {e}")
        return []


def ask_required(prompt):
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
        print("\n--- Select server ---\n1. Remote HTTPS\n2. Local HTTP (no SSL)")
        while True:
            choice = input("Enter 1 or 2: ").strip()
            if choice in ("1", "2"):
                break
            print("Invalid choice. Please enter 1 or 2.")
        if choice == "1":
            base_url = os.getenv("API_BASE_URL") or ask_required("API base URL (e.g. https://host/v1): ")
        else:
            host = re.sub(r"^https?://", "", os.getenv("LOCAL_HOST") or ask_required("Local server IP: ")).rstrip("/")
            port = os.getenv("LOCAL_PORT") or ask_required("Local server port: ")
            base_url = f"http://{host}:{port}/v1"
            local = True
    base_url = base_url.rstrip("/")
    local = local or base_url.startswith("http://")   # never send the remote key over plain http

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
    parser = argparse.ArgumentParser(description="Convert Odoo helpdesk tickets into knowledge-base entries using an OpenAI-compatible API.")
    parser.add_argument("input_file", help="CSV file exported from Odoo")
    parser.add_argument("--base-url", help="API base URL, e.g. https://host/v1 (overrides API_BASE_URL)")
    parser.add_argument("--api-key", help="API key (overrides API_KEY; prefer .env)")
    parser.add_argument("--model", help="Model identifier (overrides MODEL)")
    parser.add_argument("--response-format", choices=["json_schema", "json_object", "none"],
                        help="Structured output mode (overrides RESPONSE_FORMAT)")
    parser.add_argument("--skip-unresolved", action="store_true",
                        help="Do not save tickets where no resolution steps were found")
    args = parser.parse_args()

    base_name = os.path.splitext(os.path.basename(args.input_file))[0]
    txt_path = f"kb_{base_name}.txt"
    failed_file = f"failed_{base_name}.txt"

    base_url, headers, model_name = resolve_settings(args)
    response_format = (args.response_format or os.getenv("RESPONSE_FORMAT", "json_schema")).lower()
    no_think_setting = os.getenv("NO_THINK", "auto").lower()
    no_think = ("qwen3" in model_name.lower()) if no_think_setting == "auto" else no_think_setting == "true"

    logging.info(f"Using {base_url} with model '{model_name}' (response_format={response_format}, no_think={no_think})")
    config = {"url": f"{base_url}/chat/completions", "model": model_name, "headers": headers,
              "response_format": response_format, "no_think": no_think}

    try:
        df = pd.read_csv(args.input_file, dtype=str)   # dtype=str keeps ticket numbers like 08164 intact
    except FileNotFoundError:
        logging.error(f"Could not find {args.input_file}")
        return

    missing = [c for c in (COL_NUMBER, COL_TITLE, COL_DESC, COL_NOTES) if c not in df.columns]
    if missing:
        logging.error(f"Missing columns {missing}. Columns found: {list(df.columns)}. Edit COL_* at the top of the script.")
        return

    processed = load_processed(txt_path)
    if processed:
        logging.info(f"{len(processed)} tickets already done in '{txt_path}'. Resuming...")

    saved = 0
    with requests.Session() as session:
        session.verify = certifi.where() if base_url.startswith("https") else False
        try:
            for index, row in df.iterrows():
                ticket_number = " ".join(to_lines(row.get(COL_NUMBER))) or f"TKT-{index}"
                if ticket_number in processed:
                    continue
                logging.info(f"Processing ticket {index + 1} of {len(df)}...")
                res = process_ticket(index, row, session, config, failed_file)
                if not res:
                    continue
                if args.skip_unresolved and not res["resolution_steps"]:
                    logging.info(f"Ticket {ticket_number}: no resolution steps, not saved.")
                    log_failed(failed_file, ticket_number, res["title"], "No resolution steps")
                    continue
                write_entry(res, txt_path)
                saved += 1
        except KeyboardInterrupt:
            logging.warning("Interrupted by user (Ctrl+C).")
            sys.exit(0)
        except SystemExit as e:
            logging.error(f"Aborted to protect data. Reason: {e}")
            sys.exit(1)

    logging.info(f"Done. Saved {saved} new entries to '{txt_path}'.")
    if os.path.exists(failed_file):
        logging.info(f"Some tickets were not saved. See '{failed_file}'. Re-run to retry them.")


if __name__ == "__main__":
    main()
