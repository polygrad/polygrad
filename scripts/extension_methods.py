"""Consumer method ownership rules; C declarations remain the signature source.

Generated methods.c includes the author source exactly once. Compile it instead
of the original source, alongside extension.c. The wire adapter is internal:
frontends expose owned objects/Tensors, never pointer-valued numbers. Model
arguments are borrowed for one synchronous invocation; authors cannot retain them.
"""
import json

# Fixed-width element contracts are independent of native pointer/long widths.
SPAN_TYPES = {
    'int8_t': ('int8', 1), 'uint8_t': ('uint8', 1),
    'int16_t': ('int16', 2), 'uint16_t': ('uint16', 2),
    'int32_t': ('int32', 4), 'uint32_t': ('uint32', 4),
    'int64_t': ('int64', 8), 'uint64_t': ('uint64', 8),
    'float': ('float32', 4), 'double': ('float64', 8),
}


def describe(rules, decls, signature):
    methods, roots, objects = [], [], {}
    if not isinstance(rules, dict) or not rules or len(rules) > 256:
        raise ValueError('methods must be a nonempty object with at most 256 entries')
    for name, rule in rules.items():
        if name not in decls or not isinstance(rule, dict) or set(rule) - {'args', 'return'}:
            raise ValueError(f'{name}: invalid method declaration/rules')
        ret, params = signature(decls[name])
        annotations = rule.get('args', {})
        if set(annotations) - {p['name'] for p in params}:
            raise ValueError(f'{name}: unknown method argument')
        args = []
        for p in params:
            t, n = p['type']['qualType'], p['name']
            r = annotations.get(n)
            if t == 'PolyCtx *' and r is None:
                kind = {'kind': 'context'}
            elif t in ('int', 'double') and r is None:
                kind = {'kind': t}
            elif t == 'PolyTensor *' and r == {'tensor': 'borrowed'}:
                kind = {'kind': 'tensor'}
            elif t == 'PolyModel *' and r == {'model': 'borrowed'}:
                kind = {'kind': 'model'}
            elif t == 'const char *' and r == {'string': 'borrowed'}:
                kind = {'kind': 'string'}
            elif isinstance(r, dict) and set(r) == {'span'}:
                span = r['span']
                base = t.removeprefix('const ').removesuffix(' *')
                if (not isinstance(span, dict) or set(span) != {'length', 'direction'} or
                        not t.endswith(' *') or base not in SPAN_TYPES or
                        span['direction'] not in ('in', 'out', 'inout') or
                        t.startswith('const ') != (span['direction'] == 'in')):
                    raise ValueError(f'{name}: invalid span contract for {n}')
                indices = [i for i, p in enumerate(params) if p['name'] == span['length'] and
                           p['type']['qualType'] == 'int' and p['name'] not in annotations]
                if len(indices) != 1:
                    raise ValueError(f'{name}: span length must name an unannotated int argument')
                dtype, width = SPAN_TYPES[base]
                kind = dict(kind='span', dtype=dtype, width=width,
                            length=indices[0], direction=span['direction'])
            elif isinstance(r, dict) and set(r) == {'object'} and t.endswith(' *') and t not in ('PolyTensor *', 'PolyCtx *'):
                if not isinstance(r['object'], str) or not r['object']:
                    raise ValueError(f'{name}: invalid object type')
                kind = {'kind': 'object', 'object': r['object']}
            else:
                raise ValueError(f'{name}: unsupported or unannotated argument {n}: {t}')
            args.append(dict(kind, name=n, ctype=t))
        if len(args) > 64:
            raise ValueError(f'{name}: too many arguments')
        r = rule.get('return')
        if r in ('value', 'status') and ret in ('int', 'double') and (r != 'status' or ret == 'int'):
            result = {'kind': r, 'ctype': ret}
        elif r == 'void' and ret == 'void':
            result = {'kind': 'void'}
        elif r == {'tensor': 'owned'} and ret == 'PolyTensor *':
            result = {'kind': 'tensor'}
        elif isinstance(r, dict) and r.get('string') in ('borrowed', 'owned') and ret in ('char *', 'const char *'):
            if set(r) != ({'string', 'release'} if r['string'] == 'owned' else {'string'}):
                raise ValueError(f'{name}: string ownership requires an explicit release')
            result = {'kind': 'string', 'ownership': r['string']}
            if 'release' in r: result['release'] = r['release']
        elif isinstance(r, dict) and set(r) == {'object', 'release'} and ret.endswith(' *') and ret not in ('PolyCtx *', 'PolyTensor *'):
            if not isinstance(r['object'], str) or not r['object']:
                raise ValueError(f'{name}: invalid object type')
            result = {'kind': 'object', **r}
            contract = (ret, r['release'])
            if r['object'] in objects and objects[r['object']] != contract:
                raise ValueError(f'{name}: conflicting object contract')
            objects[r['object']] = contract
        else:
            raise ValueError(f'{name}: unsupported or unannotated return {ret}')
        if 'release' in result:
            release = result['release']
            if release not in decls:
                raise ValueError(f'{name}: missing release declaration')
            rr, rp = signature(decls[release])
            if rr != 'void' or len(rp) != 1 or rp[0]['type']['qualType'] != ret:
                raise ValueError(f'{name}: release must take the returned pointer and return void')
            roots.append(release)
        methods.append({'name': name, 'args': args, 'result': result})
        roots.append(name)
    for m in methods:
        for a in m['args']:
            if a['kind'] == 'object' and (a['object'] not in objects or objects[a['object']][0] != a['ctype']):
                raise ValueError(f"{m['name']}: object argument has no matching constructor")
    return methods, roots


PROTOTYPES = '''
EXT int poly_extension_invoke(int method, PolyCtx *ctx, void *const *handles,
    const char *const *strings, const double *values, void **out, char **text, double *value);
EXT void poly_extension_release(int method, void *handle);
EXT const char *poly_extension_span_dtype(int method, int argument);
EXT int poly_extension_span_writable(int method, int argument);
EXT int poly_extension_method_arity(int method);
'''


def generate(source, methods, export_definitions):
    c = ['/* Generated: compile this instead of the author source. */',
         '#include <stdlib.h>', '#include <string.h>', '#include <math.h>',
         f'#include {json.dumps(str(source))}', *export_definitions,
         PROTOTYPES]
    c += ['EXT int poly_extension_method_arity(int method) { switch (method) {']
    for i, m in enumerate(methods): c.append(f'case {i}: return {len(m["args"])};')
    c += ['default: return -1; }}']
    for fn in ('dtype', 'writable'):
        ret, default = ('const char *', 'NULL') if fn == 'dtype' else ('int', '0')
        c.append(f'EXT {ret} poly_extension_span_{fn}(int method, int argument) {{ switch (method) {{')
        for i, m in enumerate(methods):
            spans = [(j, a) for j, a in enumerate(m['args']) if a['kind'] == 'span']
            if not spans: continue
            c.append(f'case {i}: switch (argument) {{')
            for j, a in spans:
                value = json.dumps(a['dtype']) if fn == 'dtype' else int(a['direction'] != 'in')
                c.append(f'case {j}: return {value};')
            c.append(f'default: return {default}; }}')
        c.append(f'default: return {default}; }}}}')
    c += [
         'EXT void poly_extension_free(void *ptr) { free(ptr); }',
         'EXT void poly_extension_release(int method, void *handle) {',
         'if (!handle) return;', 'switch (method) {']
    for i, m in enumerate(methods):
        r = m['result']
        if r['kind'] in ('object', 'tensor'):
            release = r.get('release', 'poly_tensor_release')
            c.append(f'case {i}: {release}(handle); break;')
    c += ['default: break; }}',
          'EXT int poly_extension_invoke(int method, PolyCtx *ctx, void *const *handles,',
          'const char *const *strings, const double *values, void **out, char **text, double *value) {',
          '*out = NULL; *text = NULL; *value = 0; switch (method) {']
    for i, m in enumerate(methods):
        args = []
        c.append(f'case {i}: {{')
        for j, a in enumerate(m['args']):
            k = a['kind']
            if k == 'context': args.append('ctx')
            elif k in ('object', 'tensor', 'model'):
                c.append(f'if (!handles[{j}]) return -1;')
                args.append(f'({a["ctype"]})handles[{j}]')
            elif k == 'string':
                c.append(f'if (!strings[{j}]) return -1;')
                args.append(f'strings[{j}]')
            elif k == 'span':
                # The transport writes the actual element count into this
                # otherwise unused scalar slot. Never trust a caller's count.
                c.append(f'if (!isfinite(values[{j}]) || values[{j}] < 0 || '
                         f'values[{j}] > 2147483647.0 / {a["width"]} || '
                         f'values[{j}] != (int)values[{j}] || '
                         f'values[{j}] != values[{a["length"]}] || '
                         f'(values[{j}] && !handles[{j}])) return -1;')
                args.append(f'({a["ctype"]})handles[{j}]')
            else:
                c.append(f'if (!isfinite(values[{j}])) return -1;')
                if k == 'int':
                    c.append(f'if (values[{j}] < -2147483648.0 || values[{j}] > 2147483647.0 || values[{j}] != (int)values[{j}]) return -1;')
                args.append(f'({k})values[{j}]')
        call = f'{m["name"]}({", ".join(args)})'
        r = m['result']
        k = r['kind']
        if k in ('object', 'tensor'):
            c.append(f'*out = {call}; return *out ? 0 : -1;')
        elif k == 'string':
            c += [f'const char *s = {call};', 'if (!s) return -1;',
                  'size_t n = strlen(s) + 1; *text = malloc(n);',
                  'if (*text) memcpy(*text, s, n);']
            if 'release' in r: c.append(f'{r["release"]}((char *)s);')
            c.append('return *text ? 0 : -1;')
        elif k == 'status': c.append(f'return {call};')
        elif k == 'value': c.append(f'*value = {call}; return 0;')
        else: c.append(f'{call}; return 0;')
        c.append('}')
    c += ['default: return -1; }}']
    return '\n'.join(c) + '\n'
