
import json
import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw data directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "python"

# Create directory if it does not exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    """Clean extracted document text."""

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_existing_hashes():
    """Load hashes of previously collected documents."""

    existing_hashes = set()

    for file_path in RAW_DATA_DIR.glob("*.json"):
        try:
            document = json.loads(
                file_path.read_text(encoding="utf-8")
            )

            content_hash = document.get("content_hash")

            if content_hash:
                existing_hashes.add(content_hash)

        except (json.JSONDecodeError, OSError):
            print(f"Warning: Could not read {file_path.name}")

    return existing_hashes


def fetch_document(url, domain, existing_hashes):
    """Download, extract and save a webpage."""

    try:
        headers = {
            "User-Agent": "CognifyAI/1.0 (Educational Project)"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()
        response.encoding = "utf-8"

        # Parse HTML
        soup = BeautifulSoup(response.text, "html.parser")

        # Extract title
        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "Untitled Document"
        )

        # Remove unnecessary elements
        for element in soup.select(
            "script, style, nav, footer, header, "
            "aside, .related, .sphinxsidebar, a.headerlink"
        ):
            element.decompose()

        # Extract main content
        content_area = (
            soup.select_one("div.body")
            or soup.select_one("main")
            or soup.body
            or soup
        )

        extracted_text = clean_text(
            content_area.get_text(separator=" ")
        )

        if len(extracted_text) < 100:
            raise ValueError("Extracted content is too short.")

        # Generate content hash
        content_hash = hashlib.sha256(
            extracted_text.encode("utf-8")
        ).hexdigest()

        document_id = content_hash[:16]

        # Duplicate detection
        if content_hash in existing_hashes:
            print(f"\nDuplicate skipped: {title}")
            return None, "duplicate"

        # Prepare document
        document = {
            "document_id": document_id,
            "title": title,
            "source_url": url,
            "domain": domain,
            "content_hash": content_hash,
            "content": extracted_text,
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "word_count": len(extracted_text.split())
        }

        # Save document
        filename = f"{document_id}.json"
        output_path = RAW_DATA_DIR / filename

        output_path.write_text(
            json.dumps(
                document,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        # Update hashes immediately
        existing_hashes.add(content_hash)

        print("\nDocument collected successfully!")
        print(f"Title: {title}")
        print(f"Document ID: {document_id}")
        print(f"Word Count: {document['word_count']}")
        print(f"Saved At: {output_path}")

        return document, "saved"

    except requests.RequestException as error:
        print(f"\nDownload error: {error}")

    except (ValueError, OSError) as error:
        print(f"\nProcessing error: {error}")

    return None, "failed"


def collect_documents(urls, domain):
    """Collect multiple documents and display summary."""

    existing_hashes = load_existing_hashes()

    collected = 0
    duplicates = 0
    failed = 0

    print("\nStarting document collection...")
    print(f"Existing documents: {len(existing_hashes)}")

    for url in urls:

        document, status = fetch_document(
            url,
            domain,
            existing_hashes
        )

        if status == "saved":
            collected += 1

        elif status == "duplicate":
            duplicates += 1

        else:
            failed += 1

    print("\n" + "=" * 45)
    print("DOCUMENT COLLECTION SUMMARY")
    print("=" * 45)
    print(f"New documents collected: {collected}")
    print(f"Duplicates skipped: {duplicates}")
    print(f"Failed documents: {failed}")
    print(f"Total existing documents: {len(existing_hashes)}")
    print("=" * 45)


if __name__ == "__main__":

    # Official Python documentation URLs
    python_urls = [
        "https://docs.python.org/3/tutorial/introduction.html",

        "https://docs.python.org/3/tutorial/controlflow.html",

        "https://docs.python.org/3/tutorial/datastructures.html",

        "https://docs.python.org/3/tutorial/errors.html"
    ]

    collect_documents(
        urls=python_urls,
        domain="Python"
    )
