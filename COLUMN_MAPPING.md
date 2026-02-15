# Column Name Mapping

This document shows the mapping between dataset column names and code references.

## Dataset Column Names (Actual)

Your dataset uses these column names:
- `customer_satisfaction_rating` - Customer satisfaction (1-5 scale)
- `first_response_time` - First response time (in hours)
- `time_to_resolution` - Time to resolution (in hours)
- `ticket_description` - Ticket description text
- `ticket_priority` - Priority level
- `ticket_type` - Type of ticket
- `ticket_channel` - Channel used
- `response_efficiency` - Response efficiency score
- `ticket_priority_encoded` - Encoded priority (1-4)

## Code Updates

All code has been updated to:
1. **Primary**: Use the actual dataset column names
2. **Fallback**: Support old column names for backward compatibility

### Training & Feature Engineering
- Uses: `customer_satisfaction_rating`, `first_response_time`, `time_to_resolution`
- Files updated:
  - `run.py`
  - `scripts/train_models.py`
  - `ml/preprocessing/feature_engineering.py`

### API & Services
- API accepts: `first_response_time_hours`, `resolution_time_hours` (for user input)
- Internally maps to: `first_response_time`, `time_to_resolution` (for dataset)
- Files updated:
  - `app/services/ml_service.py` (handles both formats)

### Validation
- Checks for: `customer_satisfaction_rating`, `first_response_time`, `time_to_resolution`
- Files updated:
  - `scripts/validate_dataset.py`

## Column Name Reference

| Dataset Column | Old Code Name | Status |
|---------------|---------------|--------|
| `customer_satisfaction_rating` | `satisfaction_rating` | ✅ Updated |
| `first_response_time` | `first_response_time_hours` | ✅ Updated |
| `time_to_resolution` | `resolution_time_hours` | ✅ Updated |
| `ticket_description` | `ticket_description` | ✅ Matches |
| `ticket_priority` | `ticket_priority` | ✅ Matches |
| `ticket_type` | `ticket_type` | ✅ Matches |
| `ticket_channel` | `ticket_channel` | ✅ Matches |

## Notes

- The API still accepts `first_response_time_hours` and `resolution_time_hours` in requests (for backward compatibility)
- Internally, the code maps these to the dataset column names
- All training and feature engineering uses the actual dataset column names
- The validation script checks for the actual dataset column names


