"""Power plant column mapping for data power plant capacity.csv records.

Notes:
- This mapping targets per-year expanded records (see data_loader.py).
"""

PP_RECORD_MAP = {
    "region_code": "PPRegion",
    "tech_code": "PPCode",
    "owner_code": "PPOwner",
    "owner_name": "PPOwnerName",
    "technology": "PPTechnologyName",
    "PPPowerPlantName": "PPPowerPlantName",
    "PPL3Machine": "PPL3Machine",
    "PPCarbonTradeCategory": "PPCarbonTradeCategory",
    "PPIdentitySource": "PPIdentitySource",
    "PPCapacity": "PPCapacity",
    "PPYear": "PPYear",
}
