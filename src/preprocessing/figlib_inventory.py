
"""
SEIS 764 — Artificial Intelligence
Wildfire Smoke Detection Project

Role 1: Dataset Preparation and Preprocessing

HPWREN FIgLib Dataset Inventory

Purpose:
    Read the HPWREN FIgLib archive and create a CSV inventory
    of available image files without downloading JPEG images.

Output:
    data/metadata/figlib_inventory.csv

Notes:
    - Handles URL-encoded positive timestamps (%2B).
    - Preserves original image URLs.
    - Inventories all discoverable sequences by default.
    - Reports sequences that could not be inventoried.
"""

import csv
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

BASE_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
INDEX_URL = urljoin(BASE_URL, "index.html")

OUTPUT_FILE = Path("data/metadata/figlib_inventory.csv")
FAILED_FILE = Path("data/metadata/figlib_failed_sequences.csv")

# None = inspect all discoverable sequences.
# Set to 3 for a quick pilot test.
MAX_EVENTS = None

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html",
}

CSV_FIELDS = [
    "event_group_id",
    "camera_id",
    "capture_epoch_s",
    "image_filename",
    "source_url",
    "relative_smoke_s",
]

FAILED_FIELDS = [
    "event_group_id",
    "index_url",
    "reason",
]


# ------------------------------------------------------------
# HTML Parser
# ------------------------------------------------------------

class LinkParser(HTMLParser):
    """Extract hyperlinks from HTML pages."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def get_links(url):
    """Retrieve links from an HTML index page."""

    request = Request(
        url,
        headers=REQUEST_HEADERS,
    )

    with urlopen(request, timeout=30) as response:
        html = response.read().decode(
            "utf-8",
            errors="replace",
        )

    parser = LinkParser()
    parser.feed(html)

    return parser.links


# ------------------------------------------------------------
# Discover Image Sequences
# ------------------------------------------------------------

def get_event_directories():
    """
    Find image-sequence index pages.

    Example:
        20160604_FIRE_rm-n-mobo-c/index.html
    """

    print(f"Reading archive index: {INDEX_URL}")

    links = get_links(INDEX_URL)
    events = []

    for link in links:

        if not link.lower().endswith("/index.html"):
            continue

        event_id = link.split("/")[0]

        # Ignore Tar/index.html and other non-event links.
        if not re.match(r"^\d{8}_", event_id):
            continue

        event_index_url = urljoin(INDEX_URL, link)

        events.append((event_id, event_index_url))

    return sorted(set(events))


# ------------------------------------------------------------
# Parse Image Filenames
# ------------------------------------------------------------

def parse_filename(filename):
    """
    Parse image filenames such as:

        1465063200_-02400.jpg
        1465065600_+00000.jpg
        1465068000_+02400.jpg

    URL-encoded filenames such as %2B are decoded before
    being passed to this function.

    Returns:
        (capture_epoch_s, relative_smoke_s)
    """

    match = re.fullmatch(
        r"(\d{10})_([+-]\d+)\.jpe?g",
        filename,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    return (
        int(match.group(1)),
        int(match.group(2)),
    )


# ------------------------------------------------------------
# Inventory Individual Sequence
# ------------------------------------------------------------

def inventory_event(event_id, event_index_url):
    """
    Read the image links for one sequence.

    Does not download JPEG images.
    """

    records = []

    # Provisional camera identifier from sequence name.
    camera_id = event_id.split("_")[-1]

    links = get_links(event_index_url)

    for link in links:

        # Preserve the source URL exactly as constructed.
        image_url = urljoin(event_index_url, link)

        # Decode %2B to + for filename parsing.
        filename = unquote(
            Path(urlparse(image_url).path).name
        )

        parsed = parse_filename(filename)

        if parsed is None:
            continue

        capture_epoch_s, relative_smoke_s = parsed

        records.append({
            "event_group_id": event_id,
            "camera_id": camera_id,
            "capture_epoch_s": capture_epoch_s,
            "image_filename": filename,
            "source_url": image_url,
            "relative_smoke_s": relative_smoke_s,
        })

    return records


# ------------------------------------------------------------
# Save CSV Files
# ------------------------------------------------------------

def save_csv(path, records, fields):
    """Write records to a CSV file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("HPWREN FIgLib Dataset Inventory")
    print("=" * 60)

    try:
        events = get_event_directories()

    except (HTTPError, URLError, TimeoutError) as error:
        print(f"Unable to access archive index: {error}")
        return

    print(f"\nDiscovered {len(events)} image sequences.")

    if not events:
        print("No image sequences found.")
        return

    selected_events = (
        events if MAX_EVENTS is None
        else events[:MAX_EVENTS]
    )

    all_records = []
    failed_sequences = []
    successful_sequences = 0

    for number, (event_id, event_index_url) in enumerate(
        selected_events,
        start=1,
    ):

        print(
            f"[{number}/{len(selected_events)}] "
            f"Inspecting: {event_id}"
        )

        try:
            records = inventory_event(
                event_id,
                event_index_url,
            )

            if not records:
                failed_sequences.append({
                    "event_group_id": event_id,
                    "index_url": event_index_url,
                    "reason": "No matching JPEG filenames found",
                })

                print("  No matching images found.")
                continue

            all_records.extend(records)
            successful_sequences += 1

            before_count = sum(
                r["relative_smoke_s"] < 0
                for r in records
            )

            after_count = sum(
                r["relative_smoke_s"] >= 0
                for r in records
            )

            print(
                f"  Images: {len(records)} "
                f"(before: {before_count}, "
                f"at/after: {after_count})"
            )

        except (HTTPError, URLError, TimeoutError) as error:

            failed_sequences.append({
                "event_group_id": event_id,
                "index_url": event_index_url,
                "reason": str(error),
            })

            print(f"  Error: {error}")

    # Sort by sequence and capture timestamp.
    all_records.sort(
        key=lambda r: (
            r["event_group_id"],
            r["capture_epoch_s"],
        )
    )

    save_csv(
        OUTPUT_FILE,
        all_records,
        CSV_FIELDS,
    )

    save_csv(
        FAILED_FILE,
        failed_sequences,
        FAILED_FIELDS,
    )

    total_before = sum(
        r["relative_smoke_s"] < 0
        for r in all_records
    )

    total_after = sum(
        r["relative_smoke_s"] >= 0
        for r in all_records
    )

    print("\n" + "=" * 60)
    print("INVENTORY SUMMARY")
    print("=" * 60)

    print(f"Sequences discovered: {len(events):,}")
    print(f"Sequences inspected: {len(selected_events):,}")
    print(f"Sequences with images: {successful_sequences:,}")
    print(f"Sequences failed/empty: {len(failed_sequences):,}")

    print(f"\nTotal image records: {len(all_records):,}")
    print(f"Before reference point: {total_before:,}")
    print(f"At/after reference point: {total_after:,}")

    print(f"\nInventory saved: {OUTPUT_FILE}")
    print(f"Failed sequences saved: {FAILED_FILE}")

    print("\nNo JPEG image files were downloaded.")


if __name__ == "__main__":
    main()
