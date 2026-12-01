"""Reference v1.0 read-only API contracts. Fail closed on unexpected schema."""

def trip_id(value):
    if isinstance(value, str): return value
    if isinstance(value, dict) and isinstance(value.get('type'), str) and isinstance(value.get('number'), str):
        return value['type']+value['number']
    return None

def validate(payload, kind, expected=None):
    if not isinstance(payload,dict) or type(payload.get('status')) is not int:
        raise ValueError('invalid response envelope')
    if payload['status']!=1: raise ValueError('application rejection')
    data=payload.get('data')
    if kind=='travel':
        if not isinstance(data,list) or not any(isinstance(x,dict) and trip_id(x.get('tripId'))==expected for x in data):
            raise ValueError('expected trip absent')
    elif kind=='trip':
        if not isinstance(data,dict) or trip_id(data.get('tripId'))!=expected: raise ValueError('trip identity mismatch')
    elif kind=='list':
        if not isinstance(data,list) or any(not isinstance(x,dict) for x in data): raise ValueError('invalid list')
    elif kind=='user':
        if not isinstance(data,dict) or str(data.get('userId',data.get('id')))!=str(expected): raise ValueError('user identity mismatch')
    else: raise ValueError('unknown contract')
    return data


# Relative frequencies of the three already validated read-only workflows.
# Keep a canonical order so the default deterministic k6 sequence is unchanged.
DEFAULT_BUSINESS_MIX = {"travel": 55, "orders": 25, "user_profile": 20}

def business_mix(config):
    if config.get("workload_profile", "business") != "business":
        raise ValueError("only the validated business profile is supported")
    weights = config.get("business_mix", DEFAULT_BUSINESS_MIX)
    if (not isinstance(weights, dict) or set(weights) != set(DEFAULT_BUSINESS_MIX)
            or any(type(v) is not int or v <= 0 or v > 100 for v in weights.values())
            or sum(weights.values()) != 100):
        raise ValueError("business_mix requires positive integer percentages for travel, orders, user_profile summing to 100")
    return {k: weights[k] for k in DEFAULT_BUSINESS_MIX}
