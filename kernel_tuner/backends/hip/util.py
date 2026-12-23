try:
    from hip import hip, hiprtc
except (ImportError, RuntimeError):
    hip = None


def hip_check(call_result):
    """helper function to check return values of hip calls"""
    err = call_result[0]
    result = call_result[1:]
    if len(result) == 1:
        result = result[0]
    if isinstance(err, hip.hipError_t) and err != hip.hipError_t.hipSuccess:
        _, error_name = hip.hipGetErrorName(err)
        _, error_str = hip.hipGetErrorString(err)
        raise RuntimeError(f"{error_name}: {error_str}")
    return result



def get_device_properties(device):
    """Return the hipDeviceProp_t of a device

    hip-python before 10 fills in a hipDeviceProp_t that the caller passes in:
    hipGetDeviceProperties(props, device). hip-python 10 (ROCm 10) returns a new
    object instead: hipGetDeviceProperties(device).
    """
    try:
        return hip_check(hip.hipGetDeviceProperties(device))
    except TypeError:
        props = hip.hipDeviceProp_t()
        hip_check(hip.hipGetDeviceProperties(props, device))
        return props


def to_str(value):
    """Return a str for a property that is bytes (hip-python before 10) or str (hip-python 10)"""
    return value.decode("utf-8") if isinstance(value, bytes) else value
