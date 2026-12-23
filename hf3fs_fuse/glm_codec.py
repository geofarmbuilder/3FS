def pack_kv324(data, scales):
    if len(data) != 18432:
        raise ValueError(f"data must be 18432 bytes for a full 64-token page, got {len(data)}")
    if len(scales) != 2304:
        raise ValueError(f"scales must be 2304 bytes for a full 64-token page, got {len(scales)}")
    return bytes(data) + bytes(scales)


def unpack_kv324(page):
    if len(page) != 20736:
        raise ValueError(f"page must be 20736 bytes (18432 data + 2304 scales), got {len(page)}")
    return bytes(page[:18432]), bytes(page[18432:])
