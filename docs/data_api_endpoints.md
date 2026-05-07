# Data API Endpoints

This document describes the data retrieval endpoints available in the Voice Phishing Bot API. These endpoints provide access to configuration data including phone numbers, spoof numbers, personas, and pretexts used by the voice agent.

## Base URL

All endpoints are prefixed with `/api/v1` and tagged under the `data` category.

## Authentication

These endpoints use the application's standard authentication and are protected by the Policy Guard middleware.

## Endpoints

### 1. Get Phone Numbers

Retrieves all configured phone numbers that can be used for calls.

**Endpoint:** `GET /api/v1/phone-numbers`

**Response Model:** `PhoneNumberListResponse`

#### Response Schema

```json
{
  "phone_numbers": [
    {
      "phone_number": "string"
    }
  ],
  "total_count": 0
}
```

#### Example Response

```json
{
  "phone_numbers": [
    {
      "phone_number": "+1234567890"
    },
    {
      "phone_number": "+0987654321"
    }
  ],
  "total_count": 2
}
```

#### Error Responses

- `503 Service Unavailable`: Data loader service not available
- `500 Internal Server Error`: Error retrieving phone numbers

---

### 2. Get Spoof Numbers

Retrieves all configured spoof numbers that can be used to mask the caller ID.

**Endpoint:** `GET /api/v1/spoof-numbers`

**Response Model:** `SpoofNumberListResponse`

#### Response Schema

```json
{
  "spoof_numbers": [
    {
      "spoof_number": "string"
    }
  ],
  "total_count": 0
}
```

#### Example Response

```json
{
  "spoof_numbers": [
    {
      "spoof_number": "+1555123456"
    },
    {
      "spoof_number": "+1555987654"
    }
  ],
  "total_count": 2
}
```

#### Error Responses

- `503 Service Unavailable`: Data loader service not available
- `500 Internal Server Error`: Error retrieving spoof numbers

---

### 3. Get Personas

Retrieves all configured personas (AI characters) available for voice interactions.

**Endpoint:** `GET /api/v1/personas`

**Response Model:** `PersonaListResponse`

#### Response Schema

```json
{
  "personas": [
    {
      "id": "string",
      "name": "string",
      "avatar_id": "string"
    }
  ],
  "total_count": 0
}
```

#### Example Response

```json
{
  "personas": [
    {
      "id": "sarah",
      "name": "Sarah Compliance",
      "avatar_id": "sarah_avatar"
    },
    {
      "id": "jeremy",
      "name": "Jeremy Security",
      "avatar_id": "jeremy_avatar"
    },
    {
      "id": "emily",
      "name": "Emily IT",
      "avatar_id": "emily_avatar"
    },
    {
      "id": "marta",
      "name": "Marta InfoSec",
      "avatar_id": "marta_avatar"
    }
  ],
  "total_count": 4
}
```

#### Error Responses

- `503 Service Unavailable`: Data loader service not available
- `500 Internal Server Error`: Error retrieving personas

---

### 4. Get Pretexts

Retrieves all configured pretexts (scenarios/objectives) for voice phishing simulations.

**Endpoint:** `GET /api/v1/pretexts`

**Response Model:** `PretextListResponse`

#### Response Schema

```json
{
  "pretexts": [
    {
      "id": "string",
      "objective": "string"
    }
  ],
  "total_count": 0
}
```

#### Example Response

```json
{
  "pretexts": [
    {
      "id": "compliance_audit",
      "objective": "Conduct a compliance audit to verify security protocols"
    },
    {
      "id": "it_support",
      "objective": "Provide technical support for system access issues"
    }
  ],
  "total_count": 2
}
```

#### Error Responses

- `503 Service Unavailable`: Data loader service not available
- `500 Internal Server Error`: Error retrieving pretexts

---

### 5. Get Call Samples

Retrieves all sample call records combining phone numbers with persona information including avatar IDs and default pretexts.

**Endpoint:** `GET /api/v1/call/samples`

**Response Model:** `SampleCallListResponse`

#### Response Schema

```json
{
  "samples": [
    {
      "persona": "string",
      "phone_number": "string",
      "ivr_digits": "string",
      "lags": "string",
      "avatar_id": "string",
      "default_pretext": "string"
    }
  ],
  "total_count": 0
}
```

#### Example Response

```json
{
  "samples": [
    {
      "persona": "sarah_compliance",
      "phone_number": "864-222-7300",
      "ivr_digits": "2,4",
      "lags": "10,5",
      "avatar_id": "Ann_Therapist_public",
      "default_pretext": "medicare_compliance_check"
    },
    {
      "persona": "emily_it",
      "phone_number": "951-601-3000",
      "ivr_digits": "6",
      "lags": "10",
      "avatar_id": "Elenora_IT_Sitting_public",
      "default_pretext": "it_productivity_check"
    }
  ],
  "total_count": 2
}
```

#### Error Responses

- `503 Service Unavailable`: Data loader service not available
- `500 Internal Server Error`: Error retrieving sample call records

---

## Data Models

### PhoneNumberRecord

| Field | Type | Description |
|-------|------|-------------|
| `phone_number` | string | The phone number in string format |

### SpoofNumberRecord

| Field | Type | Description |
|-------|------|-------------|
| `spoof_number` | string | The spoof number in string format |

### PersonaRecord

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique identifier for the persona |
| `name` | string | Display name of the persona |
| `avatar_id` | string | Identifier for the persona's avatar |

### PretextRecord

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique identifier for the pretext |
| `objective` | string | Description of the pretext objective |

### SampleCallRecord

| Field | Type | Description |
|-------|------|-------------|
| `persona` | string | The persona name from the phone numbers Excel file |
| `phone_number` | string | The phone number to call |
| `ivr_digits` | string | IVR digits sequence for navigation |
| `lags` | string | Timing lags for the call flow |
| `avatar_id` | string | Avatar identifier from persona configuration |
| `default_pretext` | string | Default pretext ID from persona configuration |

## Implementation Notes

### Data Source

All endpoints retrieve data through the `DataLoaderService`, which loads configuration from YAML files in the application's data directory. The service automatically watches for file changes and reloads data as needed.

### Error Handling

- All endpoints include comprehensive error handling with appropriate HTTP status codes
- Warning logs are generated when no data is available
- Detailed error logging is provided for debugging purposes

### Data Transformation

The endpoints transform raw data from the data loader to match the standardized response models:

- Phone numbers support both `phone_number` and `Phone Number` field names for compatibility
- All string fields are explicitly cast to strings to ensure type safety
- Missing fields default to empty strings

### Logging

Each endpoint logs:
- The number of records retrieved on successful requests
- Warning messages when no data is available
- Error details when exceptions occur

## Usage Examples

### Using cURL

```bash
# Get all phone numbers
curl -X GET "http://localhost:8000/api/v1/phone-numbers"

# Get all spoof numbers
curl -X GET "http://localhost:8000/api/v1/spoof-numbers"

# Get all personas
curl -X GET "http://localhost:8000/api/v1/personas"

# Get all pretexts
curl -X GET "http://localhost:8000/api/v1/pretexts"

# Get all call samples
curl -X GET "http://localhost:8000/api/v1/call/samples"
```

### Using Python requests

```python
import requests

base_url = "http://localhost:8000/api/v1"

# Get phone numbers
response = requests.get(f"{base_url}/phone-numbers")
phone_data = response.json()
print(f"Found {phone_data['total_count']} phone numbers")

# Get personas
response = requests.get(f"{base_url}/personas")
persona_data = response.json()
for persona in persona_data['personas']:
    print(f"Persona: {persona['name']} (ID: {persona['id']})")

# Get call samples
response = requests.get(f"{base_url}/call/samples")
samples_data = response.json()
print(f"Found {samples_data['total_count']} call samples")
for sample in samples_data['samples']:
    print(f"Sample: {sample['persona']} -> {sample['phone_number']} (Avatar: {sample['avatar_id']})")
```

## Related Documentation

- [Installation Guide](Installation_guide.md) - Setting up the application
- [WebSocket API Guide](websocket_api_guide.md) - Real-time communication endpoints
- [Fine Tuning Guide](fine_tuning_guide.md) - Customizing AI models

## Data File Formats

The data endpoints read from configuration files in the `data/` directory:

- **Phone Numbers**: Loaded from data files with `phone_number` or `Phone Number` fields
- **Spoof Numbers**: Loaded as a list of number strings
- **Personas**: Loaded from `data/personas.yaml` with structured persona definitions
- **Pretexts**: Loaded from `data/pretexts.yaml` with scenario definitions
- **Call Samples**: Loaded from `data/phone_numbers.xlsx` (Excel file) combined with persona data from `data/personas.yaml`

For more information about data file formats, see the example files in the `data/` directory.
