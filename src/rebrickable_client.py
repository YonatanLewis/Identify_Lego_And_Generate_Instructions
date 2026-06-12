import requests
from typing import Dict, Any, List, Optional
from .config import REBRICKABLE_API_KEY, REBRICKABLE_BASE

# Set authorization header if API key is available
HEADERS = {"Authorization": f"key {REBRICKABLE_API_KEY}"} if REBRICKABLE_API_KEY else {}


def _get(url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Performs a single GET request and returns the JSON response."""
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def paged_get(url: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Fetches all paginated results from the Rebrickable API."""
    out = []
    page = 1
    params = params.copy() if params else {}
    while True:
        params.update({"page": page})
        data = _get(url, params=params)
        results = data.get("results", [])
        out.extend(results)
        if not data.get("next"):
            break
        page += 1
    return out


def get_part_colors(part_num: str) -> List[Dict[str, Any]]:
    """Gets all available colors for a specific LEGO part."""
    url = f"{REBRICKABLE_BASE}/parts/{part_num}/colors/"
    return paged_get(url)


def get_color_info(color_id: int) -> Dict[str, Any]:
    """Retrieves detailed info about a specific LEGO color."""
    url = f"{REBRICKABLE_BASE}/colors/{color_id}/"
    return _get(url)


def build_part_image_url(part_num: str, color_id: int) -> str:
    """Constructs a direct image URL for a given part/color combination."""
    return f"https://cdn.rebrickable.com/media/parts/{color_id}/{part_num}.png"
