# Public Data Identity Policy

Plant and L3 machine identity fields in the public data are pseudonymized.

Published files use stable aliases such as `PLANT-A1B2C3D4E5` and `UNIT-A1B2C3D4E5` instead of direct plant or unit names. The aliases preserve model joins, outage schedule lookup, and machine-level calibration behavior without exposing direct asset names.

The private alias map is generated under `data_private/identity_alias_map.csv`. That folder is ignored by Git and must not be uploaded to a public repository.
