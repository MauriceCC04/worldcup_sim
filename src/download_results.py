from __future__ import annotations

import argparse
import ssl
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


def download_bytes(url: str, timeout: int = 60) -> bytes:
    """Download bytes with a certificate-friendly path on macOS.

    macOS framework Python installations sometimes do not know where the local
    CA bundle is, which causes CERTIFICATE_VERIFY_FAILED. We first try requests
    with certifi, then urllib with certifi's CA file, then plain urllib. We do
    not disable SSL verification.
    """
    try:
        import requests  # type: ignore

        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.content
    except ImportError:
        pass
    except Exception as exc:
        requests_error = exc
    else:  # pragma: no cover
        requests_error = None

    try:
        import certifi  # type: ignore

        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, timeout=timeout, context=context) as response:
            return response.read()
    except ImportError:
        pass
    except Exception as exc:
        certifi_error = exc
    else:  # pragma: no cover
        certifi_error = None

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read()
    except urllib.error.URLError as exc:
        details = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" in details:
            raise RuntimeError(
                "SSL certificate verification failed while downloading the data.\n"
                "Try one of these fixes:\n"
                "  1) pip install -r requirements.txt\n"
                "  2) python -m pip install requests certifi\n"
                "  3) On macOS framework Python, run the bundled Install Certificates.command\n"
                "  4) Or manually download the CSV with curl:\n"
                f"     curl -L {url} -o data/results.csv\n"
            ) from exc
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public international football results CSV.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Raw CSV URL.")
    parser.add_argument("--out", type=Path, default=Path("data/results.csv"), help="Output CSV path.")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(download_bytes(args.url))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
