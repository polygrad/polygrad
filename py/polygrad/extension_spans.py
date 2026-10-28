"""Synchronous, typed host-buffer loans for managed extension methods."""
import ctypes as c
import sys

TYPES = {
    'int8': ('b', 1), 'uint8': ('B', 1),
    'int16': ('h', 2), 'uint16': ('H', 2),
    'int32': ('il', 4), 'uint32': ('IL', 4),
    'int64': ('ql', 8), 'uint64': ('QL', 8),
    'float32': ('f', 4), 'float64': ('d', 8),
}


def validate_span(a, args):
    index = a.get('length')
    if (not isinstance(a.get('dtype'), str) or a['dtype'] not in TYPES or
            type(a.get('width')) is not int or a['width'] != TYPES[a['dtype']][1] or
            type(index) is not int or not 0 <= index < len(args) or
            args[index].get('kind') != 'int' or a.get('direction') not in ('in', 'out', 'inout')):
        raise ValueError('invalid extension span contract')


def borrow_span(value, spec):
    try:
        view = memoryview(value)
    except TypeError as error:
        raise ValueError('extension span requires a typed contiguous buffer') from error
    fmt = view.format
    if fmt[:1] in ('@', '='):
        fmt = fmt[1:]
    elif fmt[:1] == ('<' if sys.byteorder == 'little' else '>'):
        fmt = fmt[1:]
    formats, width = TYPES[spec['dtype']]
    writable = spec['direction'] != 'in'
    if (not view.c_contiguous or len(fmt) != 1 or fmt not in formats or view.itemsize != width or
            view.nbytes > 2147483647 or (writable and view.readonly)):
        raise ValueError('extension span requires a matching contiguous native-endian buffer')
    # Read-only inputs need an owned copy; writable native buffers are borrowed.
    array = (c.c_ubyte * view.nbytes)
    owner = array.from_buffer_copy(view) if view.readonly else array.from_buffer(view)
    pointer = c.addressof(owner)
    if view.nbytes and pointer % width:
        raise ValueError('extension span is not element-aligned')
    return owner, pointer, view.nbytes, writable, view.nbytes // width


def validate_loans(loans, spec, values):
    for index, (_, _, _, _, count) in loans:
        if count != values[spec['args'][index]['length']]:
            raise ValueError('extension span length mismatch')
        values[index] = count
    for i, (_, a) in enumerate(loans):
        for _, b in loans[:i]:
            if a[2] and b[2] and (a[3] or b[3]) and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]:
                raise ValueError('extension writable spans must not overlap')
