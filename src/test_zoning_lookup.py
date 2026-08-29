"""
test_zoning_lookup.py — WestKelownaBot

Standalone test of the full address -> zone round trip, before wiring
this into query.py for real. Two steps:

  1. Geocode a plain-text address into coordinates, using Esri's public
     World Geocoding Service (same service Kelowna/Kamloops used).
  2. Query West Kelowna's live ArcGIS zoning layer
     (Public/ZoningBylaw320/MapServer/224, confirmed live and queryable)
     with those coordinates as a point, asking which zone polygon
     contains it.

If this prints a real zone code and description for a known address,
the whole approach is confirmed sound end-to-end before touching the
actual bot code.

Run: python3 test_zoning_lookup.py
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

GEOCODE_URL = "https://geocode-api.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates"
ZONING_QUERY_URL = "https://gis.westkelownacity.ca/arcgis/rest/services/Public/ZoningBylaw320/MapServer/224/query"

# Esri now blocks anonymous access to the geocoding service entirely
# (confirmed via a real 403 "Anonymous access is not allowed" response --
# this must be a policy change since Kelowna/Kamloops were built, since
# those worked without one at the time). A free ArcGIS Developer account
# and API key are required now: https://developers.arcgis.com/sign-up/
ESRI_API_KEY = os.environ.get("ESRI_API_KEY")
if not ESRI_API_KEY:
    print("ERROR: ESRI_API_KEY not set (check your .env file)")
    print("Get a free key at https://developers.arcgis.com/sign-up/")
    import sys
    sys.exit(1)

# West Kelowna's own City Hall -- a real, known, unambiguous address, good
# for confirming the pipeline works before trying anything less certain.
TEST_ADDRESS = "3731 Old Okanagan Highway, West Kelowna, BC"


def geocode_address(address: str) -> tuple[float, float] | None:
    """Returns (longitude, latitude) in WGS84, or None if no match found."""
    params = {
        "SingleLine": address,
        "f": "json",
        "outFields": "*",
        "maxLocations": 1,
        "token": ESRI_API_KEY,
    }
    resp = requests.get(GEOCODE_URL, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get("candidates", [])
    if not candidates:
        print("  DEBUG: raw response was:")
        print(f"  {data}")
        return None

    best = candidates[0]
    print(f"  Geocoded to: {best.get('address')} (score: {best.get('score')})")
    location = best["location"]
    return location["x"], location["y"]


def query_zone(longitude: float, latitude: float) -> dict | None:
    """Queries the live zoning layer for the polygon containing this
    point. Returns the matching feature's attributes, or None if the
    point doesn't fall inside any zoned polygon (e.g. outside city
    limits, or a gap in the data)."""
    geometry = {"x": longitude, "y": latitude, "spatialReference": {"wkid": 4326}}
    params = {
        "geometry": str(geometry).replace("'", '"'),
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "Zone,Description,Status",
        "returnGeometry": "false",
        "f": "json",
    }
    resp = requests.get(ZONING_QUERY_URL, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if "error" in data:
        print(f"  ArcGIS query error: {data['error']}")
        return None

    features = data.get("features", [])
    if not features:
        return None

    return features[0]["attributes"]


def main():
    print(f"Testing address: {TEST_ADDRESS}")
    print("\nStep 1: Geocoding...")
    coords = geocode_address(TEST_ADDRESS)

    if not coords:
        print("  FAILED: no geocoding match found.")
        return

    longitude, latitude = coords
    print(f"  Coordinates: {longitude}, {latitude}")

    print("\nStep 2: Querying zoning layer...")
    zone_info = query_zone(longitude, latitude)

    if not zone_info:
        print("  FAILED: no zone polygon found at these coordinates.")
        return

    print("\n=== RESULT ===")
    print(f"Zone: {zone_info.get('Zone')}")
    print(f"Description: {zone_info.get('Description')}")
    print(f"Status: {zone_info.get('Status')}")


if __name__ == "__main__":
    main()