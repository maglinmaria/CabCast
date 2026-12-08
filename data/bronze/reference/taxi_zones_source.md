Official NYC TLC Taxi Zone Boundaries
====================================

Source: NYC Taxi & Limousine Commission (TLC), Taxi Zone Shapefile.
Download URL: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
TLC trip-record data page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Downloaded: 2026-12-05
Local archive: data/bronze/reference/taxi_zones.zip
SHA-256: F6D711917BB4340F8F644D5366C51665489EB2D426DD1A4A55677721AE5ADF17

Archive contents: ESRI Shapefile (taxi_zones.shp with .shx, .dbf, .prj, and .cpg sidecars).
The .prj declares NAD83 / New York Long Island (US survey feet), identified by
GeoPandas/PROJ as EPSG:2263. The dashboard reprojects these official boundaries
to EPSG:4326 for Plotly's GeoJSON geographic projection. It does not alter the
source archive or the existing taxi_zone_lookup.csv.

The shapefile contains 263 LocationID features, including EWR. The local TLC
lookup contains 265 IDs. IDs 264 (Unknown/N/A) and 265 (Outside of NYC/N/A)
have no official polygon in this archive. EWR has an official polygon but is
excluded from the five-borough NYC map. These non-spatial or non-NYC demand rows
remain available in the existing aggregates and are reported separately when
included by the active dashboard filters.
