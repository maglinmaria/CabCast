# CabCast Forecast API

The API is implemented in `src/api/main.py`. It uses the existing `forecast_next_24_hours()` service for forecasts and loads the registered model through that service. The API does not load the model at startup.

## Start the API

From the repository root in PowerShell, with the project dependencies installed in `.venv`:

```powershell
python -m venv .venv  # only when creating the environment for the first time
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

If `.venv` already exists, omit the `venv` creation command.

The server reads the local MLflow tracking database and artifacts, TLC zone lookup, and historical feature partitions described in [mlops.md](mlops.md).

Open Swagger UI at <http://127.0.0.1:8000/docs>. The machine-readable OpenAPI document is at <http://127.0.0.1:8000/openapi.json>.

## Endpoints

### `GET /`

Returns API name, description, Swagger URL, and OpenAPI URL.

### `GET /health`

Returns `status: "ok"` and the service name when the API process responds. This endpoint reports process health only; it does not load or check the model or historical data.

### `POST /forecast`

Accepts an ISO 8601, timezone-naive origin timestamp and a nonempty list of unique positive integer taxi zone IDs:

```json
{
  "origin_timestamp": "2022-12-31T23:00:00",
  "zone_ids": [132],
  "include_uncertainty": false
}
```

`include_uncertainty` is optional and defaults to `false`. When `true`, each item in `predictions` also includes `predicted_lower`, `predicted_upper`, and `confidence_level`, and the response includes an `uncertainty` summary object describing the calibrated Mondrian Conformalized Quantile Regression (CQR) method and 2021 Q4 evaluation coverage/width.

The origin must be exactly **23:00**, matching the trained daily forecast schedule. Zone IDs must exist in the TLC lookup used by the model loader. The service requires a complete 169-hour historical hourly-by-zone grid through the origin. It returns one prediction per hour and requested zone.

Successful responses have this shape:

```json
{
  "origin_timestamp": "2022-12-31T23:00:00",
  "model_name": "CabCast_Demand_Forecaster",
  "model_version": "1",
  "predictions": [
    {
      "forecast_timestamp": "2023-01-01T00:00:00",
      "pickup_zone_id": 132,
      "predicted_pickup_count": 309.9021678781021
    },
    {
      "forecast_timestamp": "2023-01-01T01:00:00",
      "pickup_zone_id": 132,
      "predicted_pickup_count": 140.2101082162254
    },
    {
      "forecast_timestamp": "2023-01-01T23:00:00",
      "pickup_zone_id": 132,
      "predicted_pickup_count": 254.8648896051221
    }
  ]
}
```

This is an abbreviated response from the archived model for the historical 2022-12-31 23:00 origin; the middle 21 hourly records are omitted here. For a request with one zone, the API returns 24 prediction objects. For multiple zones it returns 24 objects per zone.

PowerShell request example:

```powershell
$body = @{
    origin_timestamp = "2022-12-31T23:00:00"
    zone_ids = @(132, 161)
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8000/forecast" `
    -ContentType "application/json" `
    -Body $body
```

## Error responses

Error bodies use `detail`. Request-shape validation may also include an `errors` list with field names and messages. Internal stack traces, local file paths, and Registry connection details are not returned to clients.

For example, an invalid request has a field-level response like:

```json
{
  "detail": "Invalid request",
  "errors": [
    {
      "field": "origin_timestamp",
      "message": "must be an ISO 8601 timestamp such as 2022-12-31T23:00:00"
    }
  ]
}
```

| Status | Meaning |
|---:|---|
| `422` | Invalid request schema, timestamp format, origin time, or taxi zone IDs. |
| `503` | Registered model/zone reference data is unavailable, or the required historical feature grid is missing or incomplete. |
| `500` | Unexpected server failure; response detail is the generic `Internal server error`. |

## Historical-data limit

The checked-in feature partitions end in **December 2022**. The request example demonstrates the API using the latest stored origin and produces targets on 2023-01-01; it is a historical demonstration, not a current real-world forecast. Origins without the required historical grid fail with `503`. See [mlops.md](mlops.md) for the model contract and remaining data/signature limitations.
