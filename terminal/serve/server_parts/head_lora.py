"""Request-local output adapters. Only engines advertising head_loras participate."""


def capacity(flags):
    counts = [token.partition('=')[2] for token in flags if token.startswith('head_loras=')]
    if not counts:
        return None
    # Unknown versions must not abort an otherwise healthy engine startup.
    if len(counts) != 1 or len(counts[0]) != 1 or counts[0] not in '012345678':
        return 0
    return int(counts[0])


def keys(engine, req: dict) -> str:
    """Serialize only loaded IDs as a dense scale vector. Missing IDs are off."""
    if not isinstance(req, dict) or 'lora' not in req:
        return ''
    count = getattr(engine, 'head_loras', None)
    if count is None:  # A legacy engine without this extension.
        return ''
    items = req['lora']
    if items is None or items == []:
        return ''
    if not isinstance(items, list) or len(items) > count or not 0 < count <= 8:
        raise ValueError('lora requires a list of loaded adapters')
    scales = [0.] * count
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != {'id', 'scale'}:
            raise ValueError('lora entries must contain only id and scale')
        index, value = item['id'], item['scale']
        if type(index) is not int or not 0 <= index < count or index in seen:
            raise ValueError('lora id must be loaded and unique')
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError('lora scale must be a number in [0, 2]')
        seen.add(index)
        scales[index] = float(value)
    return ' head_lora=' + ','.join(map(str, scales))
